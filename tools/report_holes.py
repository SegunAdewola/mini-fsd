"""How much of an opening each floor model calls floor, by distance (S5f).

    pixi run -e cv python tools/report_holes.py
    pixi run -e cv python tools/report_holes.py \
        --plot docs/report/figures/holes.pdf

The S4d diagnostic as a tool, so v10's floor model and S5f's (trained with
openings) are measured the same way. Seed 0's hallway, as in the drops
figure (tools/report_drops.py), with its openings and clutter. The robot
faces the opening across its path from DISTANCES metres before its near
edge, on its own camera. At each distance the frame is rendered with and
without the openings: the hole's pixels are those that are floor without
them and not floor with them (as in the S5d test).

Per model and distance it prints two shares:

- hole called floor: of the hole's pixels, how many the model calls floor.
  Lower is better; a pixel called floor is a hole the monitor can't see.
- floor found: of the true floor in the holed frame, how much the model
  finds. A model that "sees" holes only by calling less floor everywhere
  shows up here, and so would stop the robot more on real floor.

--plot also draws the first share against distance, one line per model.
"""

import argparse
import pathlib
from collections.abc import Sequence

import numpy as np

from minifsd.eval import report
from minifsd.perception import onnx_models, picks
from minifsd.world import drops, floor_plan, scene, sim

SEED = 0
CLUTTER = 6  # nav.launch.py's default, as in the drops figure
DISTANCES = tuple(np.round(np.arange(0.5, 2.51, 0.25), 2))
MODELS = pathlib.Path("data/models")
FILES = (picks.FLOOR_196, picks.FLOOR_DROPS_196)
# The plot's names for the files, as the report calls the two models.
NAMES = {picks.FLOOR_196: "v10", picks.FLOOR_DROPS_196: "drops"}


def opening_ahead(openings: Sequence[drops.Rect]) -> drops.Rect:
    """The nearest opening across the hallway's centre line (y = 0)."""
    across = [o for o in openings if o.y_min < 0.0 < o.y_max]
    if not across:
        raise SystemExit(f"seed {SEED} has no opening across y = 0")
    return min(across, key=lambda o: o.x_min)


def frames(
    distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB with the openings, its true floor, and the hole's pixels."""
    plan = floor_plan.generate_floor_plan(SEED, rooms_per_side=4)
    world = scene.populate(plan, SEED, clutter=CLUTTER, people=0, drops=2)
    pose = floor_plan.Pose2D(
        opening_ahead(world.openings).x_min - distance, 0.0, 0.0
    )
    renders = []
    for openings in ((), world.openings):
        s = sim.Sim(plan, clutter=world.clutter, openings=openings)
        try:
            s.set_pose(pose)
            renders.append((s.render_rgb(), s.render_floor_mask()))
        finally:
            s.close()
    (_, plain), (rgb, truth) = renders
    return rgb, truth, plain & ~truth


def main(argv: Sequence[str] | None = None) -> None:
    """Prints the table for each floor model file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="*", default=list(FILES))
    parser.add_argument(
        "--plot", type=pathlib.Path, help="also draw hole called floor here"
    )
    args = parser.parse_args(argv)
    models = {
        name: onnx_models.OnnxFloor(
            MODELS / name, 2, True, MODELS / picks.COREML_CACHE
        )
        for name in args.files
    }
    rows = []
    for d in DISTANCES:
        rgb, truth, hole = frames(float(d))
        for name, model in models.items():
            pred = model.predict(rgb)
            rows.append(
                (
                    name,
                    float(d),
                    int(hole.sum()),
                    float(pred[hole].mean()) if hole.any() else float("nan"),
                    float(pred[truth].mean()),
                )
            )
    print("model | distance m | hole px | hole called floor | floor found")
    for name, d, n, called, found in sorted(rows):
        print(f"{name} | {d:.2f} | {n} | {called:.0%} | {found:.0%}")
    if args.plot:
        series = {
            NAMES.get(name, name): [
                (d, called) for m, d, _, called, _ in rows if m == name
            ]
            for name in args.files
        }
        report.plot_by_distance(series, "hole called floor").savefig(args.plot)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
