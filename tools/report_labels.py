"""Makes the report's labelling figure: three labelled real photos.

    pixi run python tools/report_labels.py

Three floor 15 (validation) photos, picked to show the range of the labels: a
corridor with a door and room signs, glass doors beside furniture, and a room
full of chairs. None has a person in it. Each shows the floor mask from SAM 2.1
clicks (tools/label_real.py) and the boxes drawn by hand. These are validation
photos, so showing them uses none of the test floor.
"""

import pathlib

import cv2
import numpy as np
from matplotlib import figure, patches

from minifsd.data import real_labels

FOLDER = pathlib.Path("data/real/raw/floor-15")
PICKS = (
    "PXL_20261205_025643348.NIGHT.jpg",
    "PXL_20261205_030912585.NIGHT.jpg",
    "PXL_20261205_025112503.jpg",
)
WIDTH = 1200  # pixels; the photos are 4624 wide, far more than print needs
FLOOR = np.array([0x2A, 0x78, 0xD6]) / 255  # blue, as in the E2 overlays
ALPHA = 0.45
# Room signs sit on white walls, so none of the box colours is light.
BOXES = {
    "obstacle": "#eb6834",
    "door": "#0b0b0b",
    "room_sign": "#c2185b",
    "person": "#7b3fa0",
}
NAMES = {"room_sign": "room sign"}
OUT = pathlib.Path("docs/report/figures/labels.pdf")


def panel(photo: pathlib.Path) -> tuple[np.ndarray, float, real_labels.Labels]:
    """The shrunk photo with its floor tinted, its scale, and its labels."""
    labels = real_labels.load(photo)
    if labels is None:
        raise SystemExit(f"{photo} has no labels")
    rgb = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
    scale = WIDTH / rgb.shape[1]
    size = (WIDTH, round(rgb.shape[0] * scale))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) / 255
    floor = cv2.resize(
        labels.floor.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    small[floor] = (1 - ALPHA) * small[floor] + ALPHA * FLOOR
    return small, scale, labels


def main() -> None:
    """Writes OUT."""
    fig = figure.Figure(figsize=(7.0, 2.1), dpi=200, layout="constrained")
    axes = fig.subplots(1, len(PICKS))
    seen = set()
    for ax, name in zip(axes, PICKS, strict=True):
        image, scale, labels = panel(FOLDER / name)
        ax.imshow(image)
        for box in labels.boxes:
            seen.add(box.category)
            ax.add_patch(
                patches.Rectangle(
                    (box.x * scale, box.y * scale),
                    box.w * scale,
                    box.h * scale,
                    fill=False,
                    edgecolor=BOXES[box.category],
                    linewidth=0.8,
                )
            )
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [patches.Patch(color=FLOOR, alpha=ALPHA, label="floor")]
    handles += [
        patches.Patch(
            fill=False, edgecolor=colour, label=NAMES.get(category, category)
        )
        for category, colour in BOXES.items()
        if category in seen
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
        fontsize=7,
    )
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
