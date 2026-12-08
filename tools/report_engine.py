"""Makes the report's data engine figure: four v10 val frames and labels.

    pixi run python tools/report_engine.py

Frames the models trained on, read from the val split as the data engine
wrote them (no new render). They are picked by rule, not by eye, each for
one of the data engine's randomizations at its extreme: the lowest camera,
the highest, the most glass and the dimmest light. Top row: the frame with
its labelled boxes. Bottom row: the floor mask, tinted blue as in the
other figures.
"""

import json
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import cv2
import numpy as np
from matplotlib import figure, patches

from minifsd.eval import figstyle

VAL = pathlib.Path("data/sim/v10/val")
OUT = pathlib.Path("docs/report/figures/engine.pdf")
FOUND = np.array([0x2A, 0x78, 0xD6]) / 255  # as tools/report_drops.py
ALPHA = 0.55
BOX_NAMES = {"door": "door", "room_sign": "sign", "obstacle": "obstacle"}

Meta = Mapping[str, Any]


def _light(m: Meta) -> float:
    return float(m["appearance"]["ambient"] + m["appearance"]["main_light"])


# (title, key, pick the largest?) for each column.
PICKS: Sequence[tuple[Callable[[Meta], str], Callable[[Meta], float], bool]] = (
    (
        lambda m: f"camera {m['camera_height']:.2f} m up",
        lambda m: m["camera_height"],
        False,
    ),
    (
        lambda m: f"camera {m['camera_height']:.2f} m up",
        lambda m: m["camera_height"],
        True,
    ),
    (
        lambda m: f"glass front, {m['appearance']['glass_share']:.0%}",
        lambda m: m["appearance"]["glass_share"],
        True,
    ),
    (lambda m: "dimmest light", _light, False),
)


def pick(frames: Sequence[Meta]) -> list[tuple[str, Meta]]:
    """One frame per entry of PICKS, never the same frame twice."""
    chosen: list[tuple[str, Meta]] = []
    for title, key, largest in PICKS:
        left = [
            m for m in frames if m["stem"] not in {c["stem"] for _, c in chosen}
        ]
        best = (max if largest else min)(left, key=key)
        chosen.append((title(best), best))
    return chosen


def _read(stem: str, kind: str) -> np.ndarray:
    image = cv2.imread(str(VAL / f"{stem}_{kind}.png"), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(VAL / f"{stem}_{kind}.png")
    return image


@figstyle.styled
def main() -> None:
    """Writes OUT."""
    frames = [json.loads(line) for line in (VAL / "meta.jsonl").open()]
    fig = figure.Figure(
        figsize=(figstyle.TEXT_IN, 2.9), dpi=200, layout="constrained"
    )
    axes = fig.subplots(2, len(PICKS))
    for col, (title, meta) in enumerate(pick(frames)):
        rgb = cv2.cvtColor(_read(meta["stem"], "rgb"), cv2.COLOR_BGR2RGB)
        floor = _read(meta["stem"], "floor") > 0
        top, bottom = axes[0, col], axes[1, col]
        top.imshow(rgb)
        for b in meta["boxes"]:
            top.add_patch(
                patches.Rectangle(
                    (b["x"], b["y"]),
                    b["w"],
                    b["h"],
                    fill=False,
                    edgecolor="white",
                    linewidth=0.8,
                )
            )
            top.text(
                b["x"] + 1,
                b["y"] - 2,
                BOX_NAMES.get(b["category"], b["category"]),
                fontsize=5,
                color="white",
                va="bottom",
            )
        tinted = rgb.astype(np.float64) / 255
        tinted[floor] = (1 - ALPHA) * tinted[floor] + ALPHA * FOUND
        bottom.imshow(tinted)
        top.set_title(title)
        for ax in (top, bottom):
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("frame, boxes")
    axes[1, 0].set_ylabel("floor mask")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
