"""The whole perception stack's time per frame (E6.6, E6.4).

    pixi run python -m minifsd.eval.stack --variant picked --label cool

The harness times each model alone; this times the Pipeline the robot runs
(minifsd.perception.picks), models and geometry together, on nyuv2-val
frames shrunk to the robot camera's 320 x 240. With --sequential the picked
models run one after another, so the two orders can be compared: it shows
whether models sharing CoreML's GPU and Neural Engine slow each other down.
E6.4 reuses it with --label cool, hot or loaded. Each run appends a row to
the log, tagged with the commit as the harness's are.
"""

import argparse
import datetime
import json
import pathlib
import time
from collections.abc import Callable, Sequence

import cv2
import numpy as np

from minifsd.eval import harness
from minifsd.geometry import frames
from minifsd.perception import picks

WIDTH, HEIGHT = 320, 240  # the robot's camera (R2)
K = frames.intrinsics_from_fovy(WIDTH, HEIGHT, 50.0)
# Level, 0.5 m up, as on the robot. The pose only steers the geometry, whose
# cost doesn't depend on it.
TRANSLATION = np.array([0.0, 0.0, 0.5])


def time_frames(
    see: Callable[[np.ndarray], object],
    frames_in: Sequence[np.ndarray],
    warmup: int = 3,
) -> list[float]:
    """Milliseconds per frame, after `warmup` untimed frames.

    The warmup runs the first frames once more, so caches and lazy setup
    (CoreML's first run, say) don't count.
    """
    for rgb in frames_in[:warmup]:
        see(rgb)
    ms = []
    for rgb in frames_in:
        start = time.perf_counter()
        see(rgb)
        ms.append((time.perf_counter() - start) * 1000.0)
    return ms


def summary(ms: Sequence[float]) -> tuple[float, float]:
    """(p50, p95) in milliseconds."""
    p50, p95 = np.percentile(ms, [50, 95])
    return float(p50), float(p95)


def _frames(limit: int) -> list[np.ndarray]:
    return [
        cv2.resize(s.rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        for s in harness.load_dataset("nyuv2-val", limit)
    ]


def main(argv: Sequence[str] | None = None) -> None:
    """Times one variant and logs the result."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--variant", choices=tuple(picks.VARIANTS))
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--label", default="cool")
    parser.add_argument(
        "--models", type=pathlib.Path, default=pathlib.Path("data/models")
    )
    parser.add_argument(
        "--log",
        type=pathlib.Path,
        default=pathlib.Path("runs/harness/stack.jsonl"),
    )
    args = parser.parse_args(argv)
    parallel = None if not args.sequential else False
    see = picks.build(args.models, args.variant, args.threads, parallel)
    ms = time_frames(
        lambda rgb: see(rgb, K, frames.OPTICAL_TO_BASE, TRANSLATION),
        _frames(args.frames),
    )
    p50, p95 = summary(ms)
    order = "sequential" if args.sequential else "default order"
    print(
        f"{args.variant} ({order}), {args.label}, {len(ms)} frames: "
        f"p50 {p50:.1f} ms, p95 {p95:.1f} ms"
    )
    row = {
        "variant": args.variant,
        "parallel": picks.VARIANTS[args.variant].parallel
        and not args.sequential,
        "label": args.label,
        "threads": args.threads,
        "frames": len(ms),
        "p50_ms": p50,
        "p95_ms": p95,
        "git_commit": harness.git_commit(),
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"logged to {args.log}")


if __name__ == "__main__":
    main()
