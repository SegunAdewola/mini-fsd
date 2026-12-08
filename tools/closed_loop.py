"""Runs the closed-loop experiment headless.

    pixi run python tools/closed_loop.py
    pixi run python tools/closed_loop.py --seeds 0 --rooms 1   # a dry run

The safety-monitor runs add these flags to the first command:
    --conditions model --monitor off on --out runs/closed_loop/s3.jsonl
The perception-fault runs add one fault from the start of each run:
    --conditions model --monitor off on --seeds 0 1 2 --fault delay
    --fault-delay 0.8 --out runs/closed_loop/f2.jsonl

For each perception source (truth, model) and seed, this starts
nav.launch.py without RViz, waits for Nav2 to come up, sends the seed's
missions one after another, and appends one record per mission to
runs/closed_loop/results.jsonl. The robot starts each mission where the last
one ended. It prints the table at the end; minifsd.eval.closed_loop holds
the record format, the bump counting and the table.

--monitor on starts the safety monitor too, and each record counts the
times it stopped the robot. It needs the model's floor mask, so truth with
the monitor is refused: every forward command would be stopped as stale.

--drops N cuts N openings in the hallway floor. A mission ends early,
with outcome "fell", once the robot falls into one. A fallen robot is held
for good (ADR 0011), so the launch is stopped and a fresh one runs the rooms
left; those missions start from the spawn, not the last goal. Each record
keeps its start pose, and the table is printed a second time for the
missions whose route passed an opening.

A mission ends when the mission node reports succeeded or failed, or after
TIMEOUT seconds of sim time. Leave the Mac alone while it runs: model mode
is CPU-bound, and other work slows the robot's perception.
"""

import argparse
import os
import pathlib
import signal
import subprocess
import time
from collections.abc import Sequence

import rclpy
import rclpy.node
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String, UInt32

from minifsd.eval import closed_loop
from minifsd.faults import injector
from minifsd.perception import picks
from minifsd.world import floor_plan

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / "closed_loop" / "results.jsonl"
CONDITIONS = ("truth", "model")
MONITOR = ("off", "on")
ROOMS_PER_SIDE = 4  # nav.launch.py's default, passed so the two can't drift
CLUTTER = 6
PEOPLE = 2
TIMEOUT = 120.0  # sim seconds per mission
NAV2_WAIT = 120.0  # wall seconds for Nav2 to come up
WALL_LIMIT = 600.0  # wall seconds per mission, if the sim itself stalls


class Watcher(rclpy.node.Node):
    """Listens to what a mission needs: status, time, bumps, stops, falls."""

    def __init__(self) -> None:
        """Subscribes to the status, /clock and the running counts."""
        super().__init__("closed_loop")
        self.status: list[str] = []
        self.sim_time = 0.0
        self.bumps = 0
        self.stops = 0  # stays 0 without the monitor
        self.falls = 0  # stays 0 without drops
        self.position: tuple[float, float] | None = None  # from odom
        self.create_subscription(
            String, "mission/status", lambda m: self.status.append(m.data), 10
        )
        self.create_subscription(Clock, "clock", self._on_clock, 10)
        self.create_subscription(UInt32, "sim/collisions", self._on_bumps, 10)
        self.create_subscription(UInt32, "safety/stops", self._on_stops, 10)
        self.create_subscription(UInt32, "sim/falls", self._on_falls, 10)
        self.create_subscription(Odometry, "odom", self._on_odom, 10)
        self.mission = self.create_publisher(String, "mission", 10)
        self._state = self.create_client(GetState, "bt_navigator/get_state")

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_bumps(self, msg: UInt32) -> None:
        self.bumps = msg.data

    def _on_stops(self, msg: UInt32) -> None:
        self.stops = msg.data

    def _on_falls(self, msg: UInt32) -> None:
        self.falls = msg.data

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.position = (p.x, p.y)

    def spin_for(self, seconds: float) -> None:
        """Handles messages for a while, in wall-clock seconds."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def nav2_active(self) -> bool:
        """True once bt_navigator reports the lifecycle state 'active'."""
        if not self._state.service_is_ready():
            return False
        future = self._state.call_async(GetState.Request())
        end = time.monotonic() + 2.0
        while not future.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
        result = future.result() if future.done() else None
        return result is not None and result.current_state.label == "active"


def fault_label(fault: injector.Fault) -> str:
    """The fault as a record and the table show it, e.g. "delay 0.8 s"."""
    return {
        "none": "none",
        "blackout": "blackout",
        "delay": f"delay {fault.delay:g} s",
        "drop": f"drop {fault.drop_rate:.0%}",
        "depth_scale": f"depth x{fault.scale:g}",
    }[fault.kind]


def fault_args(fault: injector.Fault) -> str:
    """nav.launch.py's arguments for the fault."""
    return (
        f" fault:={fault.kind} fault_start:={fault.start:g}"
        f" fault_delay:={fault.delay:g} fault_drop_rate:={fault.drop_rate:g}"
        f" fault_scale:={fault.scale:g}"
    )


def run_mission(
    w: Watcher,
    condition: str,
    monitor: bool,
    seed: int,
    room: int,
    out: pathlib.Path,
    fault: str = "none",
    drops: int = 0,
) -> bool:
    """Sends one mission and records how it ended.

    Returns:
        Whether the robot fell, which ends this launch's usefulness.
    """
    w.status.clear()
    start_sim, start_bumps, start_stops = w.sim_time, w.bumps, w.stops
    start_falls = w.falls
    start_x, start_y = w.position or (None, None)
    w.mission.publish(String(data=f"go to room {room}"))
    wall_end = time.monotonic() + WALL_LIMIT
    outcome = "timeout"
    while w.sim_time - start_sim < TIMEOUT and time.monotonic() < wall_end:
        rclpy.spin_once(w, timeout_sec=0.05)
        if w.falls > start_falls:
            outcome = "fell"
            break
        ended = closed_loop.outcome_of(w.status, room)
        if ended is not None:
            outcome = ended
            break
    mission = closed_loop.Mission(
        condition=condition,
        seed=seed,
        room=room,
        outcome=outcome,
        seconds=round(w.sim_time - start_sim, 2),
        collisions=w.bumps - start_bumps,
        monitor=monitor,
        stops=w.stops - start_stops,
        fault=fault,
        falls=w.falls - start_falls,
        drops=drops,
        start_x=None if start_x is None else round(start_x, 3),
        start_y=None if start_y is None else round(start_y, 3),
    )
    closed_loop.append(mission, out)
    print(
        f"  room {room}: {outcome} in {mission.seconds:.0f} s, "
        f"{mission.collisions} collisions, {mission.stops} stops",
        flush=True,
    )
    return mission.falls > 0


def run_launch(
    condition: str,
    monitor: bool,
    seed: int,
    rooms: Sequence[int],
    out: pathlib.Path,
    fault: injector.Fault | None = None,
    drops: int = 0,
    part: int = 0,
    variant: str = "picked",
) -> list[int]:
    """One nav.launch.py run: start, wait for Nav2, missions, stop.

    Returns:
        The rooms not yet run, because the robot fell; empty otherwise.
    """
    fault = fault or injector.Fault()
    label = fault_label(fault)
    launch = (
        "source ros2_ws/install/setup.bash && ros2 launch mini_fsd_bringup "
        f"nav.launch.py seed:={seed} rooms_per_side:={ROOMS_PER_SIDE} "
        f"clutter:={CLUTTER} people:={PEOPLE} drops:={drops} "
        f"perception:={condition} "
        f"monitor:={str(monitor).lower()} rviz:=false"
    ) + (fault_args(fault) if fault.kind != "none" else "")
    # Named only when it isn't the default, so earlier runs' commands and
    # log names stay as they were.
    if variant != "picked":
        launch += f" variant:={variant}"
    tag = f"{condition}{'-monitor' if monitor else ''}-{seed}"
    if fault.kind != "none":
        tag += "-" + label.replace(" ", "").replace("%", "pc")
    if drops:
        tag += f"-drops{drops}"
    if variant != "picked":  # else it would overwrite the picked model's logs
        tag += f"-{variant}"
    if part:  # a restart after a fall keeps the earlier log
        tag += f"-part{part}"
    log = (out.parent / f"launch-{tag}.log").open("w")
    proc = subprocess.Popen(
        ["bash", "-c", launch],
        cwd=REPO,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # its own process group, to stop it whole
    )
    w = Watcher()
    try:
        deadline = time.monotonic() + NAV2_WAIT
        while not w.nav2_active():
            if time.monotonic() > deadline or proc.poll() is not None:
                raise RuntimeError(f"Nav2 didn't come up; see {log.name}")
            w.spin_for(1.0)
        w.spin_for(5.0)  # let the costmaps fill from the first frames
        for i, room in enumerate(rooms):
            if run_mission(
                w, condition, monitor, seed, room, out, label, drops
            ):
                return list(rooms[i + 1 :])
        return []
    finally:
        w.destroy_node()
        # Ctrl-C to ros2 launch only; it passes one on to each node. Sending
        # it to the whole group too would interrupt each node's cleanup.
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        log.close()


def main(argv: Sequence[str] | None = None) -> None:
    """Runs every condition and seed, then prints the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--rooms", type=int, default=4, help="missions per seed"
    )
    parser.add_argument(
        "--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS
    )
    parser.add_argument(
        "--monitor",
        nargs="+",
        default=["off"],
        choices=MONITOR,
        help="run with the safety monitor off, on, or both",
    )
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument(
        "--fault",
        default="none",
        choices=injector.KINDS,
        help="a perception fault to inject (minifsd.faults)",
    )
    parser.add_argument("--fault-start", type=float, default=0.0)
    parser.add_argument("--fault-delay", type=float, default=0.0)
    parser.add_argument("--fault-drop-rate", type=float, default=0.0)
    parser.add_argument("--fault-scale", type=float, default=1.0)
    parser.add_argument(
        "--drops", type=int, default=0, help="floor openings in the hallway"
    )
    parser.add_argument(
        "--variant",
        default="picked",
        choices=tuple(picks.VARIANTS),
        help="which models perception runs (minifsd.perception.picks)",
    )
    args = parser.parse_args(argv)
    fault = injector.Fault(
        kind=args.fault,
        start=args.fault_start,
        delay=args.fault_delay,
        drop_rate=args.fault_drop_rate,
        scale=args.fault_scale,
    )
    if fault.kind != "none" and "truth" in args.conditions:
        parser.error("faults need perception model, not truth")
    if "on" in args.monitor and "truth" in args.conditions:
        parser.error("the monitor needs perception model, not truth")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pixi", "run", "build"], cwd=REPO, check=True)
    rclpy.init()
    try:
        for seed in args.seeds:
            plan = floor_plan.generate_floor_plan(seed, ROOMS_PER_SIDE)
            rooms = closed_loop.pick_rooms(plan, args.rooms, seed)
            for condition in args.conditions:
                for setting in args.monitor:
                    monitor = setting == "on"
                    print(
                        f"{condition}, monitor {setting}, "
                        f"fault {fault_label(fault)}, drops {args.drops}, "
                        f"variant {args.variant}, "
                        f"seed {seed}, rooms {rooms}",
                        flush=True,
                    )
                    left, part = rooms, 0
                    while left:
                        left = run_launch(
                            condition,
                            monitor,
                            seed,
                            left,
                            args.out,
                            fault,
                            args.drops,
                            part,
                            args.variant,
                        )
                        part += 1
    finally:
        rclpy.shutdown()
    missions = closed_loop.load(args.out)
    print(closed_loop.markdown(closed_loop.summarize(missions)))
    plans = {
        m.seed: floor_plan.generate_floor_plan(m.seed, ROOMS_PER_SIDE)
        for m in missions
        if m.drops
    }
    exposed = [
        m
        for m in missions
        if m.drops and closed_loop.is_exposed(m, plans[m.seed])
    ]
    if exposed:
        print("Missions whose route passed an opening:")
        print(closed_loop.markdown(closed_loop.summarize(exposed)))


if __name__ == "__main__":
    main()
