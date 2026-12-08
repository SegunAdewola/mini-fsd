"""Makes the report's drops figure: an opening before and after its shaft.

    pixi run python tools/report_drops.py

Seed 0's hallway, the robot 1.07 m from the near edge of the opening across its
path, so the whole opening is in view. Top row: the opening as first built, a
flat, evenly lit lower floor with no shaft (rebuilt here by putting the old
colour back and leaving the shaft walls out). Bottom row: the pit with its shaft
walls. Columns: the render, then the picked floor model's mask. Blue is floor
found, orange is floor called where there is none (inside the opening, for the
most part), as in the floor-failure figure.
"""

import pathlib

import numpy as np
from matplotlib import figure

from minifsd.eval import figstyle
from minifsd.perception import onnx_models, picks
from minifsd.world import floor_plan, mjcf, scene, sim

SEED = 0
ROBOT_X = 1.8  # the near edge at x = 2.87 is 1.07 m ahead
S4A_LOWER_FLOOR_RGBA = "0.35 0.35 0.35 1"
MODELS = pathlib.Path("data/models")
OUT = pathlib.Path("docs/report/figures/drops.pdf")
FOUND = np.array([0x2A, 0x78, 0xD6]) / 255  # as tools/report_e2_overlays.py
FALSE = np.array([0xEB, 0x68, 0x34]) / 255
ALPHA = 0.55


def overlay(rgb: np.ndarray, pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """The render with found floor blue and false floor orange."""
    out = rgb.astype(np.float64) / 255
    for mask, colour in ((pred & truth, FOUND), (pred & ~truth, FALSE)):
        out[mask] = (1 - ALPHA) * out[mask] + ALPHA * colour
    return out


def render(look: str) -> tuple[np.ndarray, np.ndarray]:
    """RGB and the true floor mask; look "s4a" leaves out the shaft."""
    plan = floor_plan.generate_floor_plan(SEED, rooms_per_side=4)
    world = scene.populate(plan, SEED, clutter=6, people=0, drops=2)
    saved = mjcf.LOWER_FLOOR_RGBA, mjcf._add_shaft
    if look == "s4a":
        mjcf.LOWER_FLOOR_RGBA = S4A_LOWER_FLOOR_RGBA
        mjcf._add_shaft = lambda *_: None
    try:
        s = sim.Sim(plan, clutter=world.clutter, openings=world.openings)
    finally:
        mjcf.LOWER_FLOOR_RGBA, mjcf._add_shaft = saved
    s.set_pose(floor_plan.Pose2D(ROBOT_X, 0.0, 0.0))
    rgb, truth = s.render_rgb(), s.render_floor_mask()
    s.close()
    return rgb, truth


@figstyle.styled
def main() -> None:
    """Writes OUT."""
    v = picks.variant("picked")
    floor = onnx_models.OnnxFloor(
        MODELS / v.floor_file, 2, v.coreml, MODELS / picks.COREML_CACHE
    )
    fig = figure.Figure(
        figsize=(figstyle.COLUMN_IN, 2.8), dpi=200, layout="constrained"
    )
    axes = fig.subplots(2, 2)
    rows = (("s4a", "Flat lower floor"), ("s4d", "Pit"))
    for row, (look, label) in enumerate(rows):
        rgb, truth = render(look)
        panels = (rgb / 255, overlay(rgb, floor.predict(rgb), truth))
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(("Render", "Floor model")[col])
            if col == 0:
                ax.set_ylabel(label)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
