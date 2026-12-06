"""What fills one seed's world: openings, clutter and walkers (S4b).

sim_node builds its world here, so the order and the random streams live
in one tested place. The openings go first, from their own stream, and
the clutter and walkers keep off them (ADR 0011: nothing falls but the
robot). With no drops the clutter and walkers are exactly what they were
before S4b, because each keeps its own stream:

- [seed, 2]: clutter
- [seed, 3]: walkers
- [seed, 4]: the closed loop's rooms (minifsd.eval.closed_loop.pick_rooms)
- [seed, 5]: openings
"""

import dataclasses

import numpy as np

from minifsd.world import clutter as clutter_lib
from minifsd.world import drops as drops_lib
from minifsd.world import floor_plan
from minifsd.world import people as people_lib


@dataclasses.dataclass(frozen=True)
class Scene:
    """Everything in a world besides the floor plan."""

    openings: tuple[drops_lib.Rect, ...]
    clutter: tuple[clutter_lib.Box, ...]
    walkers: tuple[people_lib.Walker, ...]


def populate(
    plan: floor_plan.FloorPlan,
    seed: int,
    clutter: int,
    people: int,
    drops: int,
) -> Scene:
    """Places the openings, then clutter and walkers clear of them.

    Args:
        plan: The floor plan.
        seed: The floor plan's seed; every stream is drawn from it.
        clutter: How many boxes to try for.
        people: How many walkers to try for, 0 to 2.
        drops: How many floor openings to try for.

    Returns:
        The scene. The same arguments always give the same scene.
    """
    openings = drops_lib.generate_openings(
        plan, drops, np.random.default_rng([seed, 5])
    )
    holes = [drops_lib.as_box(o) for o in openings]
    boxes = clutter_lib.generate_clutter(
        plan, clutter, np.random.default_rng([seed, 2]), keep_off=holes
    )
    # A walker's lane keeps clear of boxes and openings alike.
    walkers = people_lib.generate_walkers(
        plan, np.random.default_rng([seed, 3]), people, [*boxes, *holes]
    )
    return Scene(openings=openings, clutter=boxes, walkers=walkers)
