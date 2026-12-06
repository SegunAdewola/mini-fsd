"""Drops: openings in the floor, like a stairwell between floors (S4a).

An opening is a hole in the hallway floor. Like clutter it is left off Nav2's
map, so only the camera can find it. The floor around the holes is built from
slabs (floor_slabs), with a lower floor below, so the camera sees no floor
through a hole and depth reaches down to the floor below.

The robot is a planar base and can't physically fall (ADR 0002), so a fall
is counted from geometry (ADR 0011): once the robot's centre is over an
opening, more than half of it is past the edge, and the sim holds it still.

Placement keeps the floor usable, as clutter's does: an opening stays in the
hallway, keeps SPAWN_CLEARANCE from the spawn, stays out of the strip in
front of each door, never overlaps another opening, and never cuts a room
off (clutter.reachable, with the opening as a blocked rectangle).
"""

import dataclasses
import itertools
import math
from collections.abc import Sequence

import numpy as np

from minifsd.world import clutter, floor_plan

SIDE_RANGE = (0.6, 1.2)  # metres, each side of an opening
# Metres from the spawn point to any opening. The safety monitor starts
# with the cells within 1.2 m of the spawn marked floor, unseen (S1); a hole
# inside that ring would be driven into as known floor (S5a).
SPAWN_CLEARANCE = 1.5
# Depth of the hallway strip in front of each door that stays solid, so a
# robot turning into a room never meets a hole on the threshold.
DOOR_ZONE_DEPTH = 1.0
TRIES_PER_OPENING = 60


@dataclasses.dataclass(frozen=True)
class Rect:
    """An axis-aligned rectangle on the floor, in metres."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


def as_box(opening: Rect) -> clutter.Box:
    """The opening as a flat clutter box, for clutter.reachable."""
    return clutter.Box(
        x=(opening.x_min + opening.x_max) / 2,
        y=(opening.y_min + opening.y_max) / 2,
        yaw=0.0,
        half_x=(opening.x_max - opening.x_min) / 2,
        half_y=(opening.y_max - opening.y_min) / 2,
        height=0.0,
        rgba=(0.0, 0.0, 0.0, 0.0),
    )


def is_fall(openings: Sequence[Rect], x: float, y: float) -> bool:
    """Whether a robot centred at (x, y) has fallen (ADR 0011).

    Args:
        openings: The floor's openings.
        x: The robot centre's x, metres.
        y: The robot centre's y, metres.

    Returns:
        True once the centre is over any opening.
    """
    # Strict comparisons: a centre exactly on the edge is still on the
    # floor, as ADR 0011 puts it.
    return any(
        o.x_min < x < o.x_max and o.y_min < y < o.y_max for o in openings
    )


def exposed(openings: Sequence[Rect], start_x: float, goal_x: float) -> bool:
    """Whether a mission's stretch of hallway has an opening in it (S5b).

    The hallway runs along x, so a route is mostly the run from the start
    to the goal. An opening that covers only part of the hallway's width
    still counts: Nav2 doesn't know it is there, so whether the robot
    passes beside it is luck, and that luck is part of the result.

    Args:
        openings: The floor's openings.
        start_x: Where the mission started.
        goal_x: The goal room's goal x, in front of its door.

    Returns:
        True if any opening's x-range overlaps the stretch between them.
    """
    low, high = min(start_x, goal_x), max(start_x, goal_x)
    # Strict, as for the fall: a stretch ending on an edge stays on floor.
    return any(o.x_min < high and low < o.x_max for o in openings)


def floor_slabs(area: Rect, holes: Sequence[Rect]) -> list[Rect]:
    """Rectangles that cover `area` except the holes, without overlapping.

    Args:
        area: The whole floor.
        holes: Openings inside it. They may overlap each other.

    Returns:
        Slabs that together cover every point of `area` outside the holes
        exactly once and no point inside a hole. With no holes, [area].
    """
    if not holes:
        return [area]
    # Every edge, clipped to the area, cuts the floor into a grid of cells.
    # Each cell is either wholly inside some hole or wholly outside all of
    # them, so its centre decides which.
    xs = _edges(area.x_min, area.x_max, [(h.x_min, h.x_max) for h in holes])
    ys = _edges(area.y_min, area.y_max, [(h.y_min, h.y_max) for h in holes])
    slabs = []
    for x0, x1 in itertools.pairwise(xs):
        start = None  # y where the current run of floor cells began
        for y0, y1 in itertools.pairwise(ys):
            if is_fall(holes, (x0 + x1) / 2, (y0 + y1) / 2):
                if start is not None:
                    slabs.append(Rect(x0, start, x1, y0))
                    start = None
            elif start is None:
                start = y0
        if start is not None:
            slabs.append(Rect(x0, start, x1, ys[-1]))
    return slabs


def _edges(
    low: float, high: float, spans: Sequence[tuple[float, float]]
) -> list[float]:
    """Sorted, distinct cut points in [low, high]: the ends and each span's."""
    cuts = {low, high}
    for a, b in spans:
        cuts.update(min(max(v, low), high) for v in (a, b))
    return sorted(cuts)


def _door_zones(plan: floor_plan.FloorPlan) -> list[Rect]:
    """The hallway strip in front of each door, which stays solid."""
    half = plan.hallway_width / 2
    zones = []
    for room in plan.rooms:
        if room.side > 0:
            y_min, y_max = half - DOOR_ZONE_DEPTH, half
        else:
            y_min, y_max = -half, -half + DOOR_ZONE_DEPTH
        zones.append(
            Rect(
                room.door_x - plan.door_width / 2,
                y_min,
                room.door_x + plan.door_width / 2,
                y_max,
            )
        )
    return zones


def _acceptable(
    plan: floor_plan.FloorPlan,
    candidate: Rect,
    placed: Sequence[Rect],
    door_zones: Sequence[Rect],
) -> bool:
    """Whether the candidate opening may join the ones already placed."""
    spawn = plan.spawn
    # Distance from the spawn to the rectangle: clamp the spawn into it.
    nearest_x = min(max(spawn.x, candidate.x_min), candidate.x_max)
    nearest_y = min(max(spawn.y, candidate.y_min), candidate.y_max)
    if math.hypot(spawn.x - nearest_x, spawn.y - nearest_y) < SPAWN_CLEARANCE:
        return False
    if any(_overlap(candidate, r) for r in [*door_zones, *placed]):
        return False
    # Builds an occupancy grid, so it runs only once the cheap checks pass.
    return clutter.reachable(plan, [as_box(o) for o in [*placed, candidate]])


def _overlap(a: Rect, b: Rect) -> bool:
    """Whether two rectangles share area; touching edges don't count."""
    return (
        a.x_min < b.x_max
        and b.x_min < a.x_max
        and a.y_min < b.y_max
        and b.y_min < a.y_max
    )


def generate_openings(
    plan: floor_plan.FloorPlan, n: int, rng: np.random.Generator
) -> tuple[Rect, ...]:
    """Places up to n openings in the hallway.

    Args:
        plan: The floor plan.
        n: How many openings to try for.
        rng: The random source; the same state gives the same openings.

    Returns:
        The openings placed. Fewer than n only if the hallway is too
        cramped to fit them within TRIES_PER_OPENING tries each.
    """
    half = plan.hallway_width / 2
    zones = _door_zones(plan)
    placed: list[Rect] = []
    for _ in range(n * TRIES_PER_OPENING):
        if len(placed) == n:
            break
        w = float(rng.uniform(*SIDE_RANGE))
        h = float(rng.uniform(*SIDE_RANGE))
        if h > plan.hallway_width:
            continue
        x = float(rng.uniform(0.0, plan.length - w))
        y = float(rng.uniform(-half, half - h))
        candidate = Rect(x, y, x + w, y + h)
        if _acceptable(plan, candidate, placed, zones):
            placed.append(candidate)
    return tuple(placed)
