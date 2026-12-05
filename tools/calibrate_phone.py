"""Calibrates the phone from its checkerboard photos (P2).

    pixi run python tools/calibrate_phone.py data/real/raw/calibration
        --square-mm 22 --out data/real/calibration.json   (one line)

Finds the board in every JPEG under the folder (subfolders too), calibrates
with minifsd.geometry.camera, and checks the result two ways: the fit's own
error, and photos held back from the fit (camera.holdout_errors), both under
1 px. The EXIF focal length is printed for comparison only: the calibrated
one comes out about 7% longer, probably because the Pixel crops each photo
after correcting its lens (decided 2026-12-05). Exits 1 if a check fails.
"""

import argparse
import math
import pathlib
import sys

import cv2
import numpy as np
from PIL import ExifTags, Image

from minifsd.geometry import camera

LIMIT_PX = 1.0  # both checks
FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)


def _exif_fx(path: pathlib.Path, width: int, height: int) -> float | None:
    """Fx in pixels from the EXIF 35 mm equivalent focal length, if any."""
    exif = Image.open(path).getexif().get_ifd(ExifTags.IFD.Exif)
    f35 = exif.get(ExifTags.Base.FocalLengthIn35mmFilm)
    if not f35:
        return None
    return float(f35) * math.hypot(width, height) / FULL_FRAME_DIAGONAL_MM


def main(argv: list[str] | None = None) -> int:
    """Runs the calibration and prints what it found."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--square-mm", type=float, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    photos = sorted(
        p
        for p in args.folder.rglob("*")
        if p.suffix.lower() in (".jpg", ".jpeg")
    )
    corners, size = [], None
    for path in photos:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        found = camera.find_corners(gray)
        if found is None:
            print(f"no board: {path}")
            continue
        this = (gray.shape[1], gray.shape[0])
        if size not in (None, this):
            print(f"{path} is {this}, not {size}: settings changed")
            return 1
        size = this
        corners.append(found)
    if size is None or len(corners) < 10:
        print(f"only {len(corners)} boards found; take more photos")
        return 1

    square_m = args.square_mm / 1000.0
    cal = camera.calibrate(corners, size, square_m=square_m)
    held = camera.holdout_errors(corners, size, square_m=square_m)
    k = cal.k
    print(f"{len(corners)} of {len(photos)} photos used, {size[0]} x {size[1]}")
    print(f"fx {k.fx:.1f}  fy {k.fy:.1f}  cx {k.cx:.1f}  cy {k.cy:.1f}")
    print(f"distortion {np.round(cal.distortion, 4).tolist()}")
    print(f"fit error {cal.rms_px:.3f} px")
    print(f"held-out errors {[round(e, 3) for e in held]} px")
    exif_fx = _exif_fx(photos[0], *size)
    if exif_fx is not None:
        gap = 100.0 * (k.fx - exif_fx) / exif_fx
        print(f"EXIF fx about {exif_fx:.1f} ({gap:+.1f}%, for comparison)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(cal.to_json() + "\n")
    print(f"written to {args.out}")
    ok = cal.rms_px < LIMIT_PX and max(held) < LIMIT_PX
    print("PASS" if ok else f"FAIL: an error is {LIMIT_PX} px or more")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
