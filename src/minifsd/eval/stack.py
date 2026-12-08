"""The whole perception stack's time per frame.

    pixi run python -m minifsd.eval.stack --variant picked --label cool

The harness times each model alone; this times the Pipeline the robot runs
(minifsd.perception.picks), models and geometry together, on nyuv2-val
frames shrunk to the robot camera's 320 x 240. With --sequential the picked
models run one after another, so the two orders can be compared: it shows
whether models sharing CoreML's GPU and Neural Engine slow each other down.
--label names the machine's state: cool, hot or loaded. Each run appends a
row to the log, tagged with the commit as the harness's are. --plot draws
one label's runs instead:

    pixi run python -m minifsd.eval.stack --plot docs/report/figures/stack.pdf
"""

import argparse
import datetime
import json
import math
import pathlib
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import cv2
import numpy as np
from matplotlib import figure as mpl_figure
from matplotlib import ticker

from minifsd.eval import figstyle, harness, report
from minifsd.geometry import frames
from minifsd.perception import picks

WIDTH, HEIGHT = 320, 240  # the robot's camera
K = frames.intrinsics_from_fovy(WIDTH, HEIGHT, 50.0)
# Level, 0.5 m up, as on the robot. The pose only steers the geometry, whose
# cost doesn't depend on it.
TRANSLATION = np.array([0.0, 0.0, 0.5])
# Row names for the plot, by (variant, parallel).
SETUP_NAMES = {
    ("fp32", False): "FP32 on the CPU, in turn",
    ("picked", False): "CoreML picks, in turn",
    ("picked", True): "CoreML picks, in parallel",
}
PLOT_LABEL = "e6.6-alternating"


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


def heat(
    see: Callable[[np.ndarray], object],
    frames_in: Sequence[np.ndarray],
    seconds: float,
    every: float = 60.0,
    clock: Callable[[], float] = time.perf_counter,
) -> list[float]:
    """Runs frames back to back for `seconds`; the p50 of each stretch.

    The fanless M1 slows as it warms, so for the hot state the stack runs
    without a break first, and the p50 of each `every` seconds shows how
    far it slowed. Frames repeat in order as often as the time allows.
    `clock` returns seconds; tests pass a fake one, since sleeps on a
    loaded CI machine overrun by more than a frame.
    """
    start = clock()
    stretches: list[list[float]] = [
        [] for _ in range(math.ceil(seconds / every))
    ]
    i = 0
    while (now := clock()) - start < seconds:
        rgb = frames_in[i % len(frames_in)]
        see(rgb)
        took = (clock() - now) * 1000.0
        stretches[min(int((now - start) / every), len(stretches) - 1)].append(
            took
        )
        i += 1
    return [float(np.median(ms)) for ms in stretches if ms]


def summary(ms: Sequence[float]) -> tuple[float, float]:
    """(p50, p95) in milliseconds."""
    p50, p95 = np.percentile(ms, [50, 95])
    return float(p50), float(p95)


@figstyle.styled
def plot(
    runs: Sequence[Mapping[str, Any]], budget_ms: float = report.BUDGET_MS
) -> mpl_figure.Figure:
    """Each run's p50 (dot) and p95 (line end), one row per setup.

    Rows run from slowest at the top to fastest at the bottom, on a log
    scale, with the budget dashed. Every run is drawn, so the spread
    between runs of one setup shows.
    """
    setups: dict[tuple[str, bool], list[Mapping[str, Any]]] = {}
    for r in runs:
        setups.setdefault((str(r["variant"]), bool(r["parallel"])), []).append(
            r
        )
    order = sorted(
        setups, key=lambda k: float(np.median([r["p50_ms"] for r in setups[k]]))
    )
    fig = mpl_figure.Figure(
        figsize=(figstyle.COLUMN_IN, 1.5), dpi=200, layout="constrained"
    )
    ax = fig.add_subplot()
    for y, key in enumerate(order):
        for r in setups[key]:
            p50, p95 = float(r["p50_ms"]), float(r["p95_ms"])
            ax.plot([p50, p95], [y, y], color=report.FRONT_COLOUR, linewidth=1)
        ax.scatter(
            [float(r["p50_ms"]) for r in setups[key]],
            [y] * len(setups[key]),
            s=36,
            zorder=3,
            facecolor=report.FRONT_COLOUR,
            edgecolor="white",
            linewidth=1,
        )
    ax.axvline(
        budget_ms, color=report.INK_SECONDARY, linewidth=1, linestyle="--"
    )
    ax.text(
        budget_ms,
        1.0,
        f" {budget_ms:.0f} ms budget",
        transform=ax.get_xaxis_transform(),
        va="bottom",
        fontsize=7,
        color=report.INK_SECONDARY,
    )
    ax.set_yticks(
        range(len(order)),
        [SETUP_NAMES.get(k, f"{k[0]}, {k[1]}") for k in order],
    )
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xscale("log")
    slowest = max(float(r["p95_ms"]) for r in runs)
    ax.set_xlim(budget_ms * 0.8, slowest * 1.15)
    ax.xaxis.set_major_locator(ticker.FixedLocator([25, 50, 100, 200, 400]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("ms per frame: p50 (dot) to p95, log scale")
    ax.tick_params(colors=report.INK_SECONDARY)
    ax.grid(axis="x", color=report.GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(report.INK_SECONDARY)
    return fig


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
    parser.add_argument(
        "--plot",
        type=pathlib.Path,
        help="draw the log's runs for --plot-label to this file; no timing",
    )
    parser.add_argument("--plot-label", default=PLOT_LABEL)
    parser.add_argument(
        "--heat",
        type=float,
        default=0.0,
        help="seconds of back-to-back frames before timing (hot)",
    )
    args = parser.parse_args(argv)
    if args.plot:
        rows = [json.loads(line) for line in args.log.read_text().splitlines()]
        plot([r for r in rows if r["label"] == args.plot_label]).savefig(
            args.plot
        )
        print(f"wrote {args.plot}")
        return
    parallel = None if not args.sequential else False
    see = picks.build(args.models, args.variant, args.threads, parallel)

    def run(rgb: np.ndarray) -> object:
        return see(rgb, K, frames.OPTICAL_TO_BASE, TRANSLATION)

    clip = _frames(args.frames)
    heat_p50s = heat(run, clip, args.heat) if args.heat > 0 else []
    for minute, p50 in enumerate(heat_p50s, 1):
        print(f"  heating, minute {minute}: p50 {p50:.1f} ms", flush=True)
    ms = time_frames(run, clip)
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
        "heat_s": args.heat,
        "heat_p50_ms": heat_p50s,
        "git_commit": harness.git_commit(),
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"logged to {args.log}")


if __name__ == "__main__":
    main()
