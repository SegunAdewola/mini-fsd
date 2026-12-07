"""The demo script: a folder of photos in, overlays out (V8, M6.2).

    pixi run python -m minifsd.demo.run --input photos/ --output runs/demo/

Runs the robot's own three models (minifsd.perception.picks, ONNX Runtime,
offline) on each photo and writes two images next to each other's names:

- <name>_overlay.png: the floor tinted green and the confident boxes
  (person, obstacle, door, room sign) drawn on the full-size photo;
- <name>_depth.png: the depth model's output as a colour map, brighter
  where the scene is nearer.

Depth stays relative here. The robot turns it into metres from its known
camera height (minifsd.perception.metric_depth), which a handheld photo
doesn't have. Each photo is shrunk to WORKING_SIZE on its long side for the
models, and the results are scaled back up to the photo. OpenCV applies the
EXIF rotation when it reads a photo, so portrait shots come out upright.
"""

import argparse
import dataclasses
import pathlib
import time
from collections.abc import Sequence

import cv2
import numpy as np

from minifsd.demo import overlay
from minifsd.eval import detection
from minifsd.perception import picks, pipeline

WORKING_SIZE = 640  # long side, in pixels, that the models see
EXTENSIONS = (".png", ".jpg", ".jpeg")
MODELS = pathlib.Path("data/models")
# Boxes drawn: as confident as the costmap needs (pipeline.MIN_SCORE).
MIN_SCORE = pipeline.MIN_SCORE
# Disparity is mapped between these percentiles of each photo, so one very
# near or very far patch doesn't wash out the rest.
DEPTH_PERCENTILES = (2.0, 98.0)


@dataclasses.dataclass(frozen=True)
class Models:
    """The three models, each a function of an RGB image."""

    floor: pipeline.Floor
    depth: pipeline.Depth
    detect: pipeline.Detect


@dataclasses.dataclass(frozen=True)
class Result:
    """One photo's outputs, at the photo's size."""

    overlay: np.ndarray  # (H, W, 3) uint8: floor and boxes on the photo
    depth: np.ndarray  # (H, W, 3) uint8 colour map, bright is near
    boxes: list[detection.Detection]  # the drawn ones, in photo pixels


def load_models(folder: pathlib.Path, variant: str, threads: int) -> Models:
    """The variant's models, or a clear stop if a file is missing.

    Raises:
        SystemExit: Naming the first missing model file.
    """
    for name in picks.files(variant):
        if not (folder / name).exists():
            raise SystemExit(f"missing model file {folder / name}")
    floor, depth, detect = picks.models(folder, variant, threads)
    return Models(floor, depth, detect)


def find_images(folder: pathlib.Path) -> list[pathlib.Path]:
    """The folder's images (png, jpg, jpeg in any case), sorted by name."""
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def line_scale(height: int, width: int) -> float:
    """How much thicker than on the robot's frames to draw on this image.

    Lines are sized for a 640-pixel working image; a 4624-pixel photo needs
    them about seven times as thick to show at the same size.
    """
    return max(1.0, max(height, width) / WORKING_SIZE)


def _colour_depth(disparity: np.ndarray) -> np.ndarray:
    """Relative disparity to an RGB colour map, bright where near."""
    low, high = np.percentile(disparity, DEPTH_PERCENTILES)
    scaled = np.clip((disparity - low) / max(high - low, 1e-6), 0.0, 1.0)
    grey = np.round(scaled * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(grey, cv2.COLORMAP_VIRIDIS)
    return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def process(rgb: np.ndarray, models: Models) -> Result:
    """Runs the models on one photo and draws their outputs.

    Args:
        rgb: (H, W, 3) uint8, any size.
        models: The floor, depth and detection models.

    Returns:
        The overlay, the depth map and the drawn boxes, at the photo's size.
    """
    h, w = rgb.shape[:2]
    scale = min(1.0, WORKING_SIZE / max(h, w))
    small = rgb
    if scale < 1.0:
        size = (round(w * scale), round(h * scale))  # OpenCV takes (w, h)
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    sy, sx = h / small.shape[0], w / small.shape[1]
    # Nearest neighbour keeps the mask boolean: no half-floor pixels.
    floor = cv2.resize(
        models.floor(small).astype(np.uint8),
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    boxes = [
        dataclasses.replace(b, x=b.x * sx, y=b.y * sy, w=b.w * sx, h=b.h * sy)
        for b in models.detect(small)
        if b.score >= MIN_SCORE
    ]
    depth = cv2.resize(
        _colour_depth(models.depth(small)),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    drawn = overlay.draw_boxes(
        overlay.draw_floor(rgb, floor), boxes, scale=line_scale(h, w)
    )
    return Result(overlay=drawn, depth=depth, boxes=boxes)


def main(argv: Sequence[str] | None = None) -> None:
    """Writes the overlay and depth map for every photo in the input folder."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--models", type=pathlib.Path, default=MODELS)
    parser.add_argument(
        "--variant", default="picked", choices=list(picks.VARIANTS)
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    paths = find_images(args.input)
    if not paths:
        raise SystemExit(f"no {'/'.join(EXTENSIONS)} images in {args.input}")
    models = load_models(args.models, args.variant, args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  skipped {path.name}: not a readable image")
            continue
        start = time.perf_counter()
        result = process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), models)
        ms = (time.perf_counter() - start) * 1000
        for kind, image in (
            ("overlay", result.overlay),
            ("depth", result.depth),
        ):
            out = args.output / f"{path.stem}_{kind}.png"
            cv2.imwrite(str(out), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"  {path.name}: {ms:.0f} ms, {len(result.boxes)} boxes")
    print(f"{len(paths)} photos, results in {args.output}/")


if __name__ == "__main__":
    main()
