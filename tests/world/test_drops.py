"""Tests for minifsd.world.drops: openings in the floor (S4a, ADR 0011)."""

import math

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from minifsd.safety import monitor
from minifsd.world import clutter, drops, floor_plan

SEEDS = st.integers(0, 5_000)


def _plan_and_openings(
    seed: int, n: int = 2
) -> tuple[floor_plan.FloorPlan, tuple[drops.Rect, ...]]:
    plan = floor_plan.generate_floor_plan(seed, rooms_per_side=4)
    return plan, drops.generate_openings(plan, n, np.random.default_rng(seed))


def _gap(rect: drops.Rect, x: float, y: float) -> float:
    """Distance from (x, y) to the rectangle, 0 inside. Written here, not
    taken from the module, so the test checks it independently."""
    dx = max(rect.x_min - x, 0.0, x - rect.x_max)
    dy = max(rect.y_min - y, 0.0, y - rect.y_max)
    return math.hypot(dx, dy)


def _overlap(a: drops.Rect, b: drops.Rect) -> bool:
    return (
        a.x_min < b.x_max
        and b.x_min < a.x_max
        and a.y_min < b.y_max
        and b.y_min < a.y_max
    )


@settings(max_examples=40, deadline=None)
@given(seed=SEEDS)
def test_openings_stay_in_the_hallway_and_clear_of_the_spawn(seed: int) -> None:
    plan, openings = _plan_and_openings(seed)
    half = plan.hallway_width / 2
    for o in openings:
        assert 0.0 <= o.x_min < o.x_max <= plan.length
        assert -half <= o.y_min < o.y_max <= half
        assert _gap(o, plan.spawn.x, plan.spawn.y) >= drops.SPAWN_CLEARANCE


@settings(max_examples=40, deadline=None)
@given(seed=SEEDS)
def test_no_opening_stands_in_front_of_a_doorway(seed: int) -> None:
    plan, openings = _plan_and_openings(seed)
    half = plan.hallway_width / 2
    for room in plan.rooms:
        # The strip of hallway a robot crosses to go through this door.
        zone = drops.Rect(
            room.door_x - plan.door_width / 2,
            half - drops.DOOR_ZONE_DEPTH if room.side > 0 else -half,
            room.door_x + plan.door_width / 2,
            half if room.side > 0 else -half + drops.DOOR_ZONE_DEPTH,
        )
        assert not any(_overlap(o, zone) for o in openings)


@settings(max_examples=40, deadline=None)
@given(seed=SEEDS)
def test_every_room_stays_reachable_past_the_openings(seed: int) -> None:
    plan, openings = _plan_and_openings(seed)
    holes = [drops.as_box(o) for o in openings]
    assert clutter.reachable(plan, holes)


@settings(max_examples=20, deadline=None)
@given(seed=SEEDS)
def test_openings_have_the_sizes_asked_and_never_overlap(seed: int) -> None:
    _, openings = _plan_and_openings(seed, n=3)
    low, high = drops.SIDE_RANGE
    for o in openings:
        assert low <= o.x_max - o.x_min <= high
        assert low <= o.y_max - o.y_min <= high
    for i, a in enumerate(openings):
        for b in openings[i + 1 :]:
            assert not _overlap(a, b)


def test_the_same_seed_gives_the_same_openings() -> None:
    assert _plan_and_openings(7) == _plan_and_openings(7)
    assert _plan_and_openings(7) != _plan_and_openings(8)


def test_with_no_openings_the_floor_is_one_slab() -> None:
    area = drops.Rect(0.0, -2.0, 10.0, 2.0)
    assert drops.floor_slabs(area, []) == [area]


AREA = drops.Rect(0.0, 0.0, 10.0, 6.0)


@st.composite
def _holes(draw: st.DrawFn) -> list[drops.Rect]:
    holes = []
    for _ in range(draw(st.integers(0, 3))):
        x0 = draw(st.floats(0.0, 9.0))
        y0 = draw(st.floats(0.0, 5.0))
        x1 = draw(st.floats(x0 + 0.1, 10.0))
        y1 = draw(st.floats(y0 + 0.1, 6.0))
        holes.append(drops.Rect(x0, y0, x1, y1))
    return holes


def _inside(r: drops.Rect, x: float, y: float) -> bool:
    return r.x_min < x < r.x_max and r.y_min < y < r.y_max


@settings(max_examples=200, deadline=None)
@given(
    holes=_holes(),
    x=st.floats(0.0, 10.0),
    y=st.floats(0.0, 6.0),
)
def test_slabs_and_holes_cover_the_floor_once_each(
    holes: list[drops.Rect], x: float, y: float
) -> None:
    slabs = drops.floor_slabs(AREA, holes)
    edges = [(r.x_min, r.x_max, r.y_min, r.y_max) for r in [*slabs, *holes]]
    # A point on an edge belongs to two pieces or none; skip those.
    assume(all(min(abs(x - a), abs(x - b)) > 1e-6 for a, b, _, _ in edges))
    assume(all(min(abs(y - c), abs(y - d)) > 1e-6 for _, _, c, d in edges))
    in_hole = any(_inside(h, x, y) for h in holes)
    slabs_here = sum(_inside(s, x, y) for s in slabs)
    assert slabs_here == (0 if in_hole else 1)


def test_a_fall_is_the_centre_over_an_opening() -> None:
    hole = drops.Rect(2.0, -0.4, 2.8, 0.4)
    assert drops.is_fall([hole], 2.1, 0.0)
    # Half the robot (radius 0.2 m) past the edge, its centre not yet.
    assert not drops.is_fall([hole], 1.95, 0.0)
    assert not drops.is_fall([hole], 2.1, 0.5)  # beside it
    assert not drops.is_fall([], 2.1, 0.0)


def test_openings_stay_out_of_the_ring_the_monitor_trusts_unseen() -> None:
    # The monitor starts with the cells near the spawn marked floor, since
    # the camera can't see them (S1). A hole there would be driven into as
    # known floor, so openings keep out of that ring, with a robot's radius
    # to spare for the cells the ring's edge cuts through.
    gap = drops.SPAWN_CLEARANCE - monitor.SPAWN_CLEAR
    assert gap >= monitor.ROBOT_RADIUS


HOLE = drops.Rect(4.0, -0.5, 5.0, 0.3)


@pytest.mark.parametrize(
    ("start_x", "goal_x", "exposed"),
    [
        (1.0, 7.0, True),  # drives the whole hole's stretch
        (7.0, 1.0, True),  # the same, coming back
        (1.0, 4.5, True),  # the goal is beside the hole
        (4.5, 9.0, True),  # starts beside it
        (1.0, 3.9, False),  # stops short
        (5.1, 9.0, False),  # starts past it
        (1.0, 4.0, False),  # stops exactly at its edge
        (4.2, 4.2, True),  # no stretch, but standing beside it
    ],
)
def test_a_mission_is_exposed_when_its_stretch_of_hallway_has_a_hole(
    start_x: float, goal_x: float, exposed: bool
) -> None:
    assert drops.exposed([HOLE], start_x, goal_x) is exposed


def test_no_openings_means_no_exposure() -> None:
    assert drops.exposed([], 1.0, 9.0) is False
