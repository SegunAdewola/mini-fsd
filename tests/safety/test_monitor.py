"""Tests for minifsd.safety.monitor: drive only onto floor seen (S1, ADR 0010).

The scene is the sim robot's: a level camera 0.5 m up with a 50 degree
vertical view, so the floor nearer than 1.07 m is never in view. An
obstacle is the plane x = D in odom, across the whole view: every pixel
whose floor point lies past D shows the obstacle (or is hidden by it).
"""

import math

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from minifsd.geometry import frames, ground
from minifsd.safety import monitor

K = frames.intrinsics_from_fovy(320, 240, 50.0)
ROTATION = frames.OPTICAL_TO_BASE  # level, looking along base x
TRANSLATION = np.array([0.0, 0.0, 0.5])
TOP_SPEED = 0.5  # MPPI's vx_max
LATENCY = 0.126  # E6.3's stack


def _mask(pose: monitor.Pose, obstacle_x: float = math.inf) -> np.ndarray:
    """What the floor model would see from pose, facing +x."""
    v, u = np.mgrid[0 : K.height, 0 : K.width]
    pixels = np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float64)
    points = ground.floor_points(pixels, K, ROTATION, TRANSLATION)
    with np.errstate(invalid="ignore"):
        floor = np.isfinite(points[:, 0]) & (points[:, 0] + pose.x < obstacle_x)
    return floor.reshape(K.height, K.width)


def _see(
    memory: monitor.FloorMemory, pose: monitor.Pose, obstacle_x: float
) -> None:
    memory.see(_mask(pose, obstacle_x), K, ROTATION, TRANSLATION, pose)


def _clear(memory: monitor.FloorMemory, pose: monitor.Pose, v: float) -> bool:
    distance = monitor.stopping_distance(v, LATENCY)
    return memory.path_clear(pose, distance)


def test_the_stopping_distance_is_reaction_plus_braking_plus_margin() -> None:
    d = monitor.stopping_distance(0.5, 0.126, decel=3.0, margin=0.1)
    assert d == pytest.approx(0.5 * 0.126 + 0.25 / 6.0 + 0.1)
    assert monitor.stopping_distance(0.0, 0.126) == 0.0
    assert monitor.stopping_distance(-0.3, 0.126) == 0.0  # forward only


def test_the_robot_can_leave_its_spawn() -> None:
    # The floor right ahead is never in view, so the spawn area is seeded.
    spawn = monitor.Pose(0.0, 0.0, 0.0)
    assert _clear(monitor.FloorMemory(spawn), spawn, TOP_SPEED)


def test_floor_seen_from_2_m_back_is_remembered_after_driving_1_m() -> None:
    start = monitor.Pose(0.0, 0.0, 0.0)
    memory = monitor.FloorMemory(start, clear_radius=0.0)  # no seed
    _see(memory, start, obstacle_x=math.inf)
    ahead = monitor.Pose(1.0, 0.0, 0.0)  # the target floor is now 1 m off
    assert _clear(memory, ahead, TOP_SPEED)


def test_floor_never_seen_is_not_driven_onto() -> None:
    # Far from the seeded spawn, with nothing seen there.
    memory = monitor.FloorMemory(monitor.Pose(0.0, 0.0, 0.0))
    away = monitor.Pose(1.0, 1.5, math.pi / 2)  # facing +y, unseen floor
    assert not _clear(memory, away, TOP_SPEED)


@given(
    st.floats(1.2, 2.2),  # obstacle base, metres ahead of the start
    st.floats(0.05, TOP_SPEED),
    st.floats(0.0, 2.0),  # where the robot has driven to
)
def test_never_drives_into_a_cell_last_seen_as_not_floor(
    obstacle: float, v: float, x: float
) -> None:
    start = monitor.Pose(0.0, 0.0, 0.0)
    memory = monitor.FloorMemory(start)
    _see(memory, start, obstacle)
    pose = monitor.Pose(x, 0.0, 0.0)
    reach = x + monitor.ROBOT_RADIUS + monitor.stopping_distance(v, LATENCY)
    assume(reach >= obstacle + memory.cell)  # the path reaches the obstacle
    assert not _clear(memory, pose, v)


# Each example drives up to 40 frames, so a per-example deadline doesn't fit.
@settings(deadline=None, max_examples=25)
@given(st.floats(0.05, TOP_SPEED), st.integers(1, 40))
def test_always_drives_on_remembered_clear_floor(v: float, steps: int) -> None:
    # Driving forward 5 cm a frame, looking all the way, over open floor.
    pose = monitor.Pose(0.0, 0.0, 0.0)
    memory = monitor.FloorMemory(pose)
    for _ in range(steps):
        _see(memory, pose, math.inf)
        assert _clear(memory, pose, v)
        pose = monitor.Pose(pose.x + 0.05, 0.0, 0.0)


def test_a_cell_reads_as_floor_again_once_the_obstacle_has_gone() -> None:
    start = monitor.Pose(0.0, 0.0, 0.0)
    memory = monitor.FloorMemory(start, clear_radius=0.0)
    _see(memory, start, obstacle_x=1.3)  # a walker 1.3 m ahead
    _see(memory, start, obstacle_x=math.inf)  # gone: the newest wins
    assert _clear(memory, monitor.Pose(1.0, 0.0, 0.0), TOP_SPEED)


def test_cells_out_of_range_are_forgotten() -> None:
    # Odometry drifts, so far memories aren't trusted (ADR 0010).
    start = monitor.Pose(0.0, 0.0, 0.0)
    memory = monitor.FloorMemory(start, clear_radius=0.0)
    _see(memory, start, math.inf)
    far = monitor.Pose(0.0, monitor.RANGE + 1.0, 0.0)
    memory.see(
        np.zeros((K.height, K.width), bool), K, ROTATION, TRANSLATION, far
    )
    assert not _clear(memory, monitor.Pose(1.0, 0.0, 0.0), TOP_SPEED)


@given(
    st.floats(-1.0, 1.0), st.floats(-2.0, 2.0), st.booleans(), st.floats(0, 5)
)
def test_turning_and_reversing_always_pass(
    v: float, w: float, clear: bool, age: float
) -> None:
    assume(v <= 0.0)
    assert monitor.limit(v, w, clear, age) == (v, w)


@given(st.floats(0.01, 1.0), st.floats(-2.0, 2.0), st.floats(0, 5))
def test_forward_motion_needs_a_clear_path_and_a_fresh_frame(
    v: float, w: float, age: float
) -> None:
    fresh = age <= monitor.MAX_AGE
    assert monitor.limit(v, w, clear=True, frame_age=age) == (
        (v, w) if fresh else (0.0, w)
    )
    assert monitor.limit(v, w, clear=False, frame_age=age) == (0.0, w)


FRESH = 0.05  # seconds, a frame well inside MAX_AGE
STALE = monitor.MAX_AGE + 0.1


def test_the_gate_passes_a_safe_command_without_a_stop() -> None:
    gate = monitor.Gate()
    decision = gate.check(0.3, 0.2, clear=True, frame_age=FRESH)
    assert (decision.v, decision.w, decision.reason) == (0.3, 0.2, None)
    assert gate.stops == 0


@pytest.mark.parametrize(
    ("clear", "age", "reason"),
    [(False, FRESH, "path"), (True, STALE, "stale"), (False, STALE, "stale")],
)
def test_a_blocked_command_says_why(
    clear: bool, age: float, reason: str
) -> None:
    # Stale wins: with an old frame, the path's state isn't known anyway.
    decision = monitor.Gate().check(0.3, 0.2, clear=clear, frame_age=age)
    assert (decision.v, decision.w, decision.reason) == (0.0, 0.2, reason)


def test_a_blocked_stretch_is_one_stop() -> None:
    gate = monitor.Gate()
    for _ in range(5):
        gate.check(0.3, 0.0, clear=False, frame_age=FRESH)
    gate.check(0.0, 0.5, clear=False, frame_age=FRESH)  # turns while blocked
    gate.check(0.3, 0.0, clear=False, frame_age=FRESH)
    assert gate.stops == 1
    gate.check(0.3, 0.0, clear=True, frame_age=FRESH)  # passes: stretch over
    gate.check(0.3, 0.0, clear=True, frame_age=STALE)
    assert gate.stops == 2


@given(
    st.lists(
        st.tuples(
            st.floats(-1.0, 1.0),
            st.floats(-2.0, 2.0),
            st.booleans(),
            st.floats(0, 5),
        ),
        max_size=30,
    )
)
def test_stops_are_the_starts_of_blocked_stretches(
    commands: list[tuple[float, float, bool, float]],
) -> None:
    gate = monitor.Gate()
    expected, blocked = 0, False
    for v, w, clear, age in commands:
        decision = gate.check(v, w, clear, age)
        assert (decision.v, decision.w) == monitor.limit(v, w, clear, age)
        if v > 0.0:  # turning and reversing neither start nor end a stretch
            now = decision.reason is not None
            expected += int(now and not blocked)
            blocked = now
        else:
            assert decision.reason is None
    assert gate.stops == expected


def _history(times: list[float]) -> monitor.PoseHistory:
    history = monitor.PoseHistory(keep=1.0)
    for t in times:
        history.add(t, monitor.Pose(t, 0.0, 0.0))  # x records the time
    return history


def test_the_pose_at_a_time_is_the_newest_at_or_before_it() -> None:
    history = _history([10.0, 10.1, 10.2])
    assert history.at(10.1) == monitor.Pose(10.1, 0.0, 0.0)
    assert history.at(10.15) == monitor.Pose(10.1, 0.0, 0.0)
    assert history.at(10.5) == monitor.Pose(10.2, 0.0, 0.0)  # newest known


def test_no_pose_before_the_history_starts() -> None:
    assert _history([10.0]).at(9.9) is None
    assert _history([]).at(10.0) is None


def test_poses_older_than_keep_are_dropped() -> None:
    history = _history([10.0, 10.5, 11.2])
    assert history.at(10.2) is None  # 10.0 is over 1 s older than 11.2
    assert history.at(10.6) == monitor.Pose(10.5, 0.0, 0.0)


@given(st.lists(st.floats(0, 100), min_size=1, max_size=40), st.floats(0, 100))
def test_the_pose_found_is_never_from_after_the_time(
    times: list[float], query: float
) -> None:
    times = sorted(times)
    found = _history(times).at(query)
    kept = [t for t in times if t >= times[-1] - 1.0]
    if query < kept[0]:
        assert found is None
    else:
        assert found is not None
        assert found.x == max(t for t in kept if t <= query)
