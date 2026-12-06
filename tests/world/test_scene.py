"""Tests for minifsd.world.scene: what fills one seed's world (S4b)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from minifsd.world import clutter, drops, floor_plan, people, scene

SEEDS = st.integers(0, 5_000)
CELL = 0.05  # clutter's grid; placement is exact only to a cell


def _plan(seed: int) -> floor_plan.FloorPlan:
    return floor_plan.generate_floor_plan(seed, rooms_per_side=4)


@settings(max_examples=20, deadline=None)
@given(seed=SEEDS)
def test_with_no_drops_the_world_is_as_before(seed: int) -> None:
    plan = _plan(seed)
    world = scene.populate(plan, seed, clutter=6, people=2, drops=0)
    # How sim_node built the world before S4b.
    boxes = clutter.generate_clutter(plan, 6, np.random.default_rng([seed, 2]))
    walkers = people.generate_walkers(
        plan, np.random.default_rng([seed, 3]), 2, boxes
    )
    assert world == scene.Scene(openings=(), clutter=boxes, walkers=walkers)


@settings(max_examples=20, deadline=None)
@given(seed=SEEDS)
def test_no_box_or_walker_lane_over_an_opening(seed: int) -> None:
    world = scene.populate(_plan(seed), seed, clutter=6, people=2, drops=2)
    for o in world.openings:
        # Points of the opening a cell in from its edge.
        for x in np.arange(o.x_min + CELL, o.x_max - CELL / 2, CELL):
            for y in np.arange(o.y_min + CELL, o.y_max - CELL / 2, CELL):
                for box in world.clutter:
                    assert not clutter.contains(box, x, y, 0.0)
        for w in world.walkers:
            for x in np.arange(w.x_start, w.x_end, CELL):
                assert not clutter.contains(
                    drops.as_box(o), x, w.y, people.RADIUS
                )


@settings(max_examples=20, deadline=None)
@given(seed=SEEDS)
def test_every_room_stays_reachable_past_boxes_and_openings(seed: int) -> None:
    plan = _plan(seed)
    world = scene.populate(plan, seed, clutter=6, people=0, drops=2)
    holes = [drops.as_box(o) for o in world.openings]
    assert clutter.reachable(plan, [*world.clutter, *holes])


def test_drops_come_from_their_own_stream() -> None:
    plan = _plan(3)
    world = scene.populate(plan, 3, clutter=0, people=0, drops=2)
    expected = drops.generate_openings(plan, 2, np.random.default_rng([3, 5]))
    assert world.openings == expected and len(expected) == 2
