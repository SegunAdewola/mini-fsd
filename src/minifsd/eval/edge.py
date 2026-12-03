"""E6: which variant of each picked model to run, and the stack's latency.

    pixi run python -m minifsd.eval.edge --log runs/harness/latency.jsonl

E6.2 made each picked model (floor, depth, boxes) a harness candidate as ONNX
FP32, INT8 and CoreML, and scripts/latency.sh times them all at 1, 2 and 4
threads in one cool session (E6.3). The rule (decided in the M5 plan): per
model and thread cap, run the fastest variant whose metric is at most
TOLERANCE worse than FP32's. The stack's latency at a cap is the sum of the
picks' p50, checked against the 50 ms budget (report.BUDGET_MS).

E6.5 adds the floor model at smaller inputs (CoreML only, at 2 threads,
since CoreML ignores the cap) as more variants under the same rule, so the
smallest size within TOLERANCE wins.

Each run's own metrics are used, so a variant whose output differs between
runs (CoreML can) is judged on the run that timed it.
"""

import argparse
import dataclasses
import pathlib
from collections.abc import Sequence

from minifsd.eval import report

TOLERANCE = 0.01  # the most a variant may lose on its metric
CAPS = (1, 2, 4)  # thread caps (ADR 0009)
NYU = "nyuv2-val"
SIM = "coco:data/sim/v10/val"
FLOOR_SIZES = (196, 168, 126)  # E6.5: short side in px; full is 238 x 322


@dataclasses.dataclass(frozen=True)
class Model:
    """One picked model and its E6.2 variants."""

    name: str
    metric: str
    higher_is_better: bool
    reference: str  # the FP32 ONNX candidate, which the others must match
    variants: tuple[str, ...]  # the reference among them
    dataset: str


MODELS = (
    Model(
        "floor",
        "iou",
        True,
        "floor-dinov2-s-v10-onnx",
        (
            "floor-dinov2-s-v10-onnx",
            "floor-dinov2-s-v10-int8",
            "floor-dinov2-s-v10-coreml",
            *(f"floor-dinov2-s-v10-coreml@{h}" for h in FLOOR_SIZES),
        ),
        NYU,
    ),
    Model(
        "depth",
        "abs_rel_global",
        False,
        "depth-student-onnx",
        ("depth-student-onnx", "depth-student-int8", "depth-student-coreml"),
        NYU,
    ),
    Model(
        "boxes",
        "map50",
        True,
        "detect-yolo26n",
        ("detect-yolo26n", "detect-yolo26n-int8", "detect-yolo26n-coreml"),
        SIM,
    ),
)


def _at_cap(
    model: Model, runs: Sequence[report.Run], threads: int
) -> dict[str, report.Run]:
    """The model's newest timed run per variant at the cap."""
    return {
        r.candidate: r
        for r in report.latest(runs, threads)
        if r.candidate in model.variants
        and r.dataset == model.dataset
        and r.p50_ms is not None
    }


def loss(model: Model, reference: report.Run, run: report.Run) -> float:
    """How much worse the run's metric is than the reference's (0 if better)."""
    gap = reference.metrics[model.metric] - run.metrics[model.metric]
    return max(0.0, gap if model.higher_is_better else -gap)


def pick(
    model: Model, runs: Sequence[report.Run], threads: int
) -> report.Run | None:
    """The fastest variant within TOLERANCE of FP32, at one thread cap.

    Returns:
        Its run, or None if FP32 wasn't timed at that cap (nothing to
        judge the others against).
    """
    found = _at_cap(model, runs, threads)
    reference = found.get(model.reference)
    if reference is None:
        return None
    # A float's last bit shouldn't decide a tie at exactly the tolerance.
    allowed = [
        r
        for r in found.values()
        if loss(model, reference, r) <= TOLERANCE + 1e-9
    ]
    return min(
        allowed, key=lambda r: (r.p50_ms, r.candidate != model.reference)
    )


def stack(picks: Sequence[report.Run | None]) -> float | None:
    """The stack's p50: the picks' sum, or None if any model has no pick."""
    if any(p is None or p.p50_ms is None for p in picks):
        return None
    return sum(
        p.p50_ms for p in picks if p is not None and p.p50_ms is not None
    )


def _ms(value: float | None) -> str:
    return report.MISSING if value is None else f"{value:.0f}"


def markdown(
    runs: Sequence[report.Run],
    models: Sequence[Model] = MODELS,
    caps: Sequence[int] = CAPS,
) -> str:
    """Two tables: every variant at every cap, then the picks per cap."""
    head = " | ".join(f"p50 @{c} (ms)" for c in caps)
    lines = [
        f"| Variant | Metric | Loss | {head} |",
        "|---|---|---|" + "---|" * len(caps),
    ]
    for model in models:
        timed = {c: _at_cap(model, runs, c) for c in caps}
        for variant in model.variants:
            row = next(
                (t[variant] for t in timed.values() if variant in t), None
            )
            ref = next(
                (
                    t[model.reference]
                    for t in timed.values()
                    if model.reference in t
                ),
                None,
            )
            score = report.MISSING
            gap = report.MISSING
            if row is not None:
                score = f"{model.metric} {row.metrics[model.metric]:.3f}"
                if ref is not None:
                    gap = f"{loss(model, ref, row):.3f}"
            p50s = " | ".join(
                _ms(timed[c][variant].p50_ms if variant in timed[c] else None)
                for c in caps
            )
            lines.append(f"| {variant} | {score} | {gap} | {p50s} |")
    names = " | ".join(m.name for m in models)
    budget = f"Budget {report.BUDGET_MS:.0f} ms"
    lines += [
        "",
        f"| Threads | {names} | Stack (ms) | {budget} |",
        "|---|" + "---|" * len(models) + "---|---|",
    ]
    for cap in caps:
        picks = [pick(m, runs, cap) for m in models]
        cells = " | ".join(
            report.MISSING if p is None else f"{p.candidate} ({_ms(p.p50_ms)})"
            for p in picks
        )
        total = stack(picks)
        verdict = (
            report.MISSING
            if total is None
            else ("met" if total <= report.BUDGET_MS else "missed")
        )
        lines.append(f"| {cap} | {cells} | {_ms(total)} | {verdict} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """Prints the E6.3 tables from a harness log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--log",
        type=pathlib.Path,
        default=pathlib.Path("runs/harness/latency.jsonl"),
    )
    args = parser.parse_args(argv)
    print(markdown(report.load(args.log)))


if __name__ == "__main__":
    main()
