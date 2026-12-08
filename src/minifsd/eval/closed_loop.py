"""The closed-loop experiment's records and table.

The same missions run with the sim's exact depth (truth) and with the
camera models (model). Each mission records how it ended, how long it took
and how many times the robot bumped into something. A bump is the start of
a run of contact, so one long scrape along a wall is one collision, not one
per tick (Bumps).

With the safety monitor on, a mission also records how many times it
stopped the robot, and the table gives monitored runs their own row.
Records from before the monitor existed load with the monitor off.

In a world with drops, a mission ends early with outcome "fell" once the
robot falls into a floor opening (ADR 0011), and records it in falls.
Records from before drops existed load with no falls.

A mission also records where it started and how many drops the world had,
so is_exposed can tell which missions' routes passed an opening.

The ROS side (tools/closed_loop.py) runs the missions and appends one
Mission per line to a JSON lines file; summarize turns them into the
report's table.
"""

import dataclasses
import json
import math
import pathlib
import statistics
from collections.abc import Callable, Sequence

import numpy as np

from minifsd.world import drops as drops_lib
from minifsd.world import floor_plan, scene

OUTCOMES = ("succeeded", "failed", "timeout", "fell")


class Bumps:
    """Counts collisions from a stream of per-tick contact counts."""

    def __init__(self) -> None:
        """Starts at zero, not touching anything."""
        self.total = 0
        self._touching = False

    def update(self, contacts: int) -> None:
        """Takes this tick's contact count; a new touch adds one."""
        touching = contacts > 0
        if touching and not self._touching:
            self.total += 1
        self._touching = touching


@dataclasses.dataclass(frozen=True)
class Mission:
    """One mission's result.

    Attributes:
        condition: "truth" or "model", the perception source.
        seed: Floor plan seed.
        room: Room number asked for.
        outcome: One of OUTCOMES.
        seconds: Sim time from sending the mission to its end.
        collisions: Bumps during the mission.
        monitor: Whether the safety monitor ran.
        stops: Times the monitor stopped the robot (Gate's count).
        fault: The perception fault injected for the run, or "none".
        falls: Falls into a floor opening, 0 or 1.
        drops: Openings in the world (nav.launch.py drops:=N).
        start_x: Where the mission started, from odom; None in older records.
        start_y: The same, y.
    """

    condition: str
    seed: int
    room: int
    outcome: str
    seconds: float
    collisions: int
    # Defaults, so records written before these fields existed still load.
    monitor: bool = False
    stops: int = 0
    fault: str = "none"  # the safety-monitor runs predate it
    falls: int = 0  # the perception-fault runs predate it
    drops: int = 0  # the first drops runs predate these three
    start_x: float | None = None
    start_y: float | None = None


@dataclasses.dataclass(frozen=True)
class Row:
    """One condition's line in the table.

    Attributes:
        condition: The perception source.
        monitor: Whether the safety monitor ran.
        missions: How many ran.
        success_rate: Share that reached the goal.
        clean_success_rate: Share that reached it without a collision.
        median_seconds: Median time of the successes; None without any.
        collisions_per_mission: Mean bumps per mission.
        stops_per_mission: Mean monitor stops; None without the monitor.
        fault: The injected fault, or "none".
        falls_per_mission: Mean falls into an opening.
    """

    condition: str
    monitor: bool
    missions: int
    success_rate: float
    clean_success_rate: float
    median_seconds: float | None
    collisions_per_mission: float
    stops_per_mission: float | None
    fault: str = "none"
    falls_per_mission: float = 0.0


def summarize(missions: Sequence[Mission]) -> list[Row]:
    """One row per condition, monitor setting and fault, in first-seen order."""
    groups = list(
        dict.fromkeys((m.condition, m.monitor, m.fault) for m in missions)
    )
    rows = []
    for condition, monitor, fault in groups:
        mine = [
            m
            for m in missions
            if (m.condition, m.monitor, m.fault) == (condition, monitor, fault)
        ]
        wins = [m for m in mine if m.outcome == "succeeded"]
        n = len(mine)
        rows.append(
            Row(
                condition=condition,
                monitor=monitor,
                missions=n,
                success_rate=len(wins) / n,
                clean_success_rate=sum(m.collisions == 0 for m in wins) / n,
                median_seconds=(
                    statistics.median(m.seconds for m in wins) if wins else None
                ),
                collisions_per_mission=sum(m.collisions for m in mine) / n,
                stops_per_mission=(
                    sum(m.stops for m in mine) / n if monitor else None
                ),
                fault=fault,
                falls_per_mission=sum(m.falls for m in mine) / n,
            )
        )
    return rows


def append(mission: Mission, path: pathlib.Path) -> None:
    """Adds one mission to a JSON lines file, creating it if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(dataclasses.asdict(mission)) + "\n")


def load(path: pathlib.Path) -> list[Mission]:
    """Reads every mission from a JSON lines file."""
    return [
        Mission(**json.loads(line))
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def pick_rooms(plan: floor_plan.FloorPlan, n: int, seed: int) -> list[int]:
    """N distinct room numbers from the plan, the same for the same seed.

    Both conditions run the same list, so they face the same missions.
    """
    numbers = [r.number for r in plan.rooms]
    rng = np.random.default_rng(
        [seed, 4]
    )  # clutter uses [seed, 2], walkers [seed, 3]
    return [int(x) for x in rng.choice(numbers, size=n, replace=False)]


def is_exposed(mission: Mission, plan: floor_plan.FloorPlan) -> bool | None:
    """Whether the mission's route passed an opening (drops.exposed).

    Args:
        mission: The record.
        plan: Its floor plan, built with the run's rooms per side.

    Returns:
        None for a record without a start, else whether an opening lies on
        the hallway between the start and the goal room.
    """
    if mission.start_x is None:
        return None
    # The openings come first, from their own stream, so they don't depend
    # on the clutter or people a run had.
    holes = scene.populate(plan, mission.seed, 0, 0, mission.drops).openings
    (room,) = [r for r in plan.rooms if r.number == mission.room]
    return drops_lib.exposed(holes, mission.start_x, room.goal.x)


def markdown(rows: Sequence[Row]) -> str:
    """The table as Markdown, for the terminal and the plan log.

    A Stops column appears only if some row ran the monitor, and a Falls
    column only if some row has a fall, so older tables keep their shape.
    """
    stops = any(r.monitor for r in rows)
    falls = any(r.falls_per_mission for r in rows)
    header = (
        "| Condition | Missions | Success | Clean success | Median s "
        "| Collisions / mission |"
    )
    rule = "|---|---|---|---|---|---|"
    if stops:
        header += " Stops / mission |"
        rule += "---|"
    if falls:
        header += " Falls / mission |"
        rule += "---|"
    lines = [header, rule]
    for r in rows:
        median = "--" if r.median_seconds is None else f"{r.median_seconds:.0f}"
        name = f"{r.condition} + monitor" if r.monitor else r.condition
        if r.fault != "none":
            name += f", {r.fault}"
        line = (
            f"| {name} | {r.missions} | {r.success_rate:.0%} "
            f"| {r.clean_success_rate:.0%} | {median} "
            f"| {r.collisions_per_mission:.2f} |"
        )
        if stops:
            per = r.stops_per_mission
            line += " -- |" if per is None else f" {per:.2f} |"
        if falls:
            line += f" {r.falls_per_mission:.2f} |"
        lines.append(line)
    return "\n".join(lines) + "\n"


@dataclasses.dataclass(frozen=True)
class Pairs:
    """The same missions with the monitor off and on, compared one by one.

    Attributes:
        better: Missions that scored lower with the monitor on.
        worse: Missions that scored higher with it on.
        ties: Missions that scored the same.
    """

    better: int
    worse: int
    ties: int


def paired(
    missions: Sequence[Mission], score: Callable[[Mission], float]
) -> Pairs:
    """Compares each mission run with the monitor off to the same one on.

    A pair is the same condition, fault, seed and room. Give it the
    missions of one run (one file); for repeats, pair each run on its own
    and add the counts, since the same mission appears once per run. A
    mission without its partner, as when a night's run was cut short, is
    left out.

    Args:
        missions: One run's records.
        score: Lower is better, e.g. collisions, or falls for the drops runs.

    Raises:
        ValueError: If a mission appears twice with the same monitor.
    """
    runs: dict[tuple[object, ...], Mission] = {}
    for m in missions:
        key = (m.condition, m.fault, m.seed, m.room, m.monitor)
        if key in runs:
            raise ValueError(f"seed {m.seed} room {m.room} appears twice")
        runs[key] = m
    better = worse = ties = 0
    for (*mission, monitor), off in runs.items():
        on = runs.get((*mission, True))
        if monitor or on is None:
            continue
        a, b = score(off), score(on)
        better += b < a
        worse += b > a
        ties += b == a
    return Pairs(better, worse, ties)


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact sign test on paired counts; ties left out.

    How likely a split at least this uneven is if the monitor made no
    difference, so each pair is a fair coin.
    """
    n = better + worse
    tail = sum(math.comb(n, k) for k in range(min(better, worse) + 1))
    return min(1.0, 2.0 * tail / float(2**n))


def latex(rows: Sequence[Row], names: Sequence[str]) -> list[str]:
    """Table rows in the report's form (Table tab:monitor).

    Columns: name, monitor, reached, clean, median seconds, bumps and
    stops per mission, and falls per mission when any row has a fall.

    Args:
        rows: From summarize.
        names: The first column, one per row (stack, fault, or "exposed").
    """
    falls = any(r.falls_per_mission for r in rows)
    lines = []
    for r, name in zip(rows, names, strict=True):
        n = r.missions
        median = "--" if r.median_seconds is None else f"{r.median_seconds:.0f}"
        stops = (
            "--"
            if r.stops_per_mission is None
            else f"{r.stops_per_mission:.2f}"
        )
        cells = [
            name,
            "on" if r.monitor else "off",
            f"{round(r.success_rate * n)}/{n}",
            f"{round(r.clean_success_rate * n)}/{n}",
            median,
            f"{r.collisions_per_mission:.2f}",
            stops,
        ]
        if falls:
            cells.append(f"{r.falls_per_mission:.2f}")
        lines.append(" & ".join(cells) + " \\\\")
    return lines


def outcome_of(status: Sequence[str], room: int) -> str | None:
    """How the mission to `room` ended, from the mission node's status lines.

    Only lines naming this room count. When a new mission replaces one that
    timed out, Nav2 aborts the old goal and the mission node reports it
    ("failed: room 106 ..."); that end belongs to the old mission.

    Args:
        status: /mission/status messages since this mission was sent.
        room: The room this mission asked for.

    Returns:
        "succeeded" or "failed", or None while it is still running. A
        rejected instruction counts as failed.
    """
    for line in status:
        word, _, rest = line.partition(":")
        if word == "rejected":
            return "failed"
        named = rest.strip().split(" ")[:2] == ["room", str(room)]
        if word in ("succeeded", "failed") and named:
            return word
    return None
