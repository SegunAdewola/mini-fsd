"""Tests for minifsd.eval.edge: the E6 pick and the stack's latency (E6.3)."""

from hypothesis import given
from hypothesis import strategies as st

from minifsd.eval import edge, report

FLOOR = edge.Model(
    name="floor",
    metric="iou",
    higher_is_better=True,
    reference="f-onnx",
    variants=("f-onnx", "f-int8", "f-coreml"),
    dataset="val",
)
DEPTH = edge.Model(
    name="depth",
    metric="abs_rel",
    higher_is_better=False,
    reference="d-onnx",
    variants=("d-onnx", "d-int8"),
    dataset="val",
)


def _run(
    candidate: str,
    score: float,
    p50: float,
    threads: int = 2,
    metric: str = "iou",
    time: str = "2026-11-29T10:00:00",
    dataset: str = "val",
) -> report.Run:
    return report.Run(
        candidate=candidate,
        task="floor",
        dataset=dataset,
        metrics={metric: score},
        p50_ms=p50,
        p95_ms=p50 * 1.1,
        threads=threads,
        time=time,
    )


def _picked(
    model: edge.Model, runs: list[report.Run], threads: int
) -> report.Run:
    found = edge.pick(model, runs, threads)
    assert found is not None
    return found


def test_the_fastest_variant_within_the_tolerance_is_picked() -> None:
    runs = [
        _run("f-onnx", 0.800, 235),
        _run("f-int8", 0.785, 115),  # 0.015 worse: out
        _run("f-coreml", 0.799, 106),
    ]
    assert _picked(FLOOR, runs, 2).candidate == "f-coreml"


def test_a_variant_that_loses_too_much_is_never_picked_however_fast() -> None:
    runs = [_run("f-onnx", 0.800, 235), _run("f-int8", 0.70, 10)]
    assert _picked(FLOOR, runs, 2).candidate == "f-onnx"


def test_for_an_error_metric_lower_is_better() -> None:
    runs = [
        _run("d-onnx", 0.365, 19, metric="abs_rel"),
        _run("d-int8", 0.372, 17, metric="abs_rel"),  # 0.007 worse: in
    ]
    assert _picked(DEPTH, runs, 2).candidate == "d-int8"
    runs[1] = _run("d-int8", 0.380, 17, metric="abs_rel")  # 0.015 worse
    assert _picked(DEPTH, runs, 2).candidate == "d-onnx"


def test_only_runs_at_the_thread_cap_count_and_the_newest_wins() -> None:
    runs = [
        _run("f-onnx", 0.80, 470, threads=1),
        _run("f-onnx", 0.80, 235, threads=2),
        _run("f-coreml", 0.80, 50, threads=4),  # another cap
        _run("f-int8", 0.80, 300, time="2026-11-28T10:00:00"),
        _run("f-int8", 0.80, 115, time="2026-11-29T11:00:00"),  # rerun
    ]
    assert _picked(FLOOR, runs, 1).p50_ms == 470
    assert _picked(FLOOR, runs, 2).candidate == "f-int8"
    assert _picked(FLOOR, runs, 2).p50_ms == 115


def test_without_the_reference_there_is_nothing_to_compare_against() -> None:
    assert edge.pick(FLOOR, [_run("f-int8", 0.9, 10)], threads=2) is None


@given(
    st.lists(
        st.tuples(st.floats(0, 1), st.floats(1, 500)), min_size=3, max_size=3
    )
)
def test_the_pick_is_never_slower_than_fp32_nor_off_by_more_than_the_tolerance(
    variants: list[tuple[float, float]],
) -> None:
    runs = [
        _run(name, score, p50)
        for name, (score, p50) in zip(FLOOR.variants, variants, strict=True)
    ]
    picked = edge.pick(FLOOR, runs, threads=2)
    assert picked is not None
    reference = runs[0]
    assert picked.p50_ms is not None and reference.p50_ms is not None
    assert picked.p50_ms <= reference.p50_ms
    loss = reference.metrics["iou"] - picked.metrics["iou"]
    assert loss <= edge.TOLERANCE + 1e-9


def test_the_stack_is_the_sum_of_the_picks_and_needs_every_model() -> None:
    floor = _run("f-coreml", 0.8, 106)
    depth = _run("d-int8", 0.36, 18, metric="abs_rel")
    assert edge.stack([floor, depth]) == 124
    assert edge.stack([floor, None]) is None


def test_the_tables_name_each_variant_and_each_cap() -> None:
    runs = [
        _run("f-onnx", 0.800, 235),
        _run("f-coreml", 0.799, 106),
        _run("d-onnx", 0.365, 19, metric="abs_rel"),
    ]
    text = edge.markdown(runs, (FLOOR, DEPTH), caps=(1, 2))
    assert "f-coreml" in text and "106" in text
    assert "125" in text  # the stack at 2 threads: 106 + 19
    assert "| 1 " in text  # the 1-thread row, with nothing logged at it


def test_the_floor_model_picks_the_smallest_input_within_the_tolerance() -> (
    None
):
    # E6.5's session: 196 loses 0.0007 IoU, 168 loses 0.0143 (out).
    floor = next(m for m in edge.MODELS if m.name == "floor")
    stem = "floor-dinov2-s-v10"
    runs = [
        _run(f"{stem}-onnx", 0.5159, 222, dataset=edge.NYU),
        _run(f"{stem}-coreml", 0.5159, 118, dataset=edge.NYU),
        _run(f"{stem}-coreml@196", 0.5152, 74.5, dataset=edge.NYU),
        _run(f"{stem}-coreml@168", 0.5016, 59.1, dataset=edge.NYU),
        _run(f"{stem}-coreml@126", 0.4943, 34.1, dataset=edge.NYU),
    ]
    assert _picked(floor, runs, 2).candidate == f"{stem}-coreml@196"
    table = edge.markdown(runs, models=[floor], caps=[2])
    for size in (196, 168, 126):
        assert f"{stem}-coreml@{size}" in table
