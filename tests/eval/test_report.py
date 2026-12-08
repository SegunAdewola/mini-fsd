"""Tests for minifsd.eval.report: results tables and Pareto fronts (T4)."""

import json
import pathlib

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from minifsd.eval import report


def _row(
    candidate: str,
    dataset: str,
    iou: float,
    p50: float,
    time: str = "2026-11-25T10:00:00",
    threads: int = 2,
) -> dict[str, object]:
    return {
        "candidate": candidate,
        "task": "floor",
        "dataset": dataset,
        "n_images": 10,
        "metrics": {"iou": iou},
        "p50_ms": p50,
        "p95_ms": p50 * 2,
        "peak_rss_mb": 400.0,
        "threads": threads,
        "device": "cpu",
        "time": time,
    }


def _log(tmp_path: pathlib.Path, rows: list[dict[str, object]]) -> pathlib.Path:
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


FIXTURE = [
    _row("classical", "nyuv2-val", 0.33, 3.0),
    _row("segformer", "nyuv2-val", 0.30, 150.0, "2026-11-25T09:00:00"),
    _row("segformer", "nyuv2-val", 0.37, 134.0),  # a later rerun wins
    _row("segformer", "sim:v9", 0.99, 130.0),
    _row("dino", "nyuv2-val", 0.47, 91.0),
    _row("dino", "sim:v9", 0.96, 76.0),
    _row("dino", "nyuv2-val", 0.10, 9.0, threads=8),  # another budget
]


def test_the_latest_run_of_a_candidate_on_a_dataset_wins(
    tmp_path: pathlib.Path,
) -> None:
    rows = report.latest(report.load(_log(tmp_path, FIXTURE)), threads=2)
    seg = [r for r in rows if r.candidate == "segformer"]
    assert {(r.dataset, r.metrics["iou"]) for r in seg} == {
        ("nyuv2-val", 0.37),
        ("sim:v9", 0.99),
    }
    assert all(r.threads == 2 for r in rows)


def test_table_has_a_row_per_candidate_and_a_column_per_dataset(
    tmp_path: pathlib.Path,
) -> None:
    rows = report.latest(report.load(_log(tmp_path, FIXTURE)), threads=2)
    table = report.table(
        rows, "floor", "iou", ["nyuv2-val", "sim:v9"], latency_from="nyuv2-val"
    )
    assert [line.candidate for line in table] == [
        "dino",
        "segformer",
        "classical",
    ]
    dino = table[0]
    assert dino.scores == {"nyuv2-val": 0.47, "sim:v9": 0.96}
    assert dino.p50_ms == 91.0 and dino.p95_ms == 182.0
    # A candidate not scored on a dataset gets no number, not a zero.
    assert table[2].scores == {"nyuv2-val": 0.33, "sim:v9": None}


def test_markdown_table_lists_every_candidate_and_marks_the_front(
    tmp_path: pathlib.Path,
) -> None:
    rows = report.latest(report.load(_log(tmp_path, FIXTURE)), threads=2)
    table = report.table(
        rows, "floor", "iou", ["nyuv2-val", "sim:v9"], latency_from="nyuv2-val"
    )
    text = report.markdown(table, "iou")
    lines = text.splitlines()
    assert lines[0].startswith("| Candidate")
    assert "nyuv2-val" in lines[0] and "sim:v9" in lines[0]
    body = lines[2:]
    assert len(body) == 3
    assert "0.470" in body[0] and "91" in body[0]
    assert "—" in body[2]  # classical has no sim:v9 score
    # dino and classical are on the front; segformer is beaten by dino.
    assert [("*" in line.split("|")[1]) for line in body] == [True, False, True]


POINTS = st.lists(
    st.tuples(
        st.floats(0, 1, allow_nan=False), st.floats(0.1, 1000, allow_nan=False)
    ),
    min_size=1,
    max_size=12,
)


def _dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] >= b[0] and a[1] <= b[1] and a != b


@given(POINTS)
def test_nothing_on_the_front_is_beaten_and_everything_off_it_is(
    points: list[tuple[float, float]],
) -> None:
    front = report.pareto_front(points)
    assert front  # a non-empty set always has a best trade-off
    for i in front:
        assert not any(_dominates(p, points[i]) for p in points)
    for i in set(range(len(points))) - set(front):
        assert any(_dominates(points[j], points[i]) for j in front)


def test_an_unknown_metric_is_an_error(tmp_path: pathlib.Path) -> None:
    rows = report.latest(report.load(_log(tmp_path, FIXTURE)), threads=2)
    with pytest.raises(KeyError):
        report.table(rows, "floor", "abs_rel", ["nyuv2-val"], "nyuv2-val")


def test_plot_writes_an_image_with_the_budget_line(
    tmp_path: pathlib.Path,
) -> None:
    rows = report.latest(report.load(_log(tmp_path, FIXTURE)), threads=2)
    lines = report.table(
        rows, "floor", "iou", ["nyuv2-val", "sim:v9"], latency_from="nyuv2-val"
    )
    figure = report.plot(lines, "iou", "nyuv2-val", budget_ms=50.0)
    labels = {t.get_text() for t in figure.axes[0].texts}
    assert {"dino", "segformer", "classical"} <= labels
    assert any("50 ms" in t for t in labels)
    path = tmp_path / "e2.png"
    figure.savefig(path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_an_untimed_run_shows_no_latency_and_stays_off_the_front(
    tmp_path: pathlib.Path,
) -> None:
    rows = [*FIXTURE, _row("da3-colab", "nyuv2-val", 0.99, float("nan"))]
    runs = report.latest(report.load(_log(tmp_path, rows)), threads=2)
    lines = report.table(runs, "floor", "iou", ["nyuv2-val"], "nyuv2-val")
    da3 = next(x for x in lines if x.candidate == "da3-colab")
    assert da3.p50_ms is None and da3.p95_ms is None
    assert not da3.on_front  # no latency, so no place on a latency front
    text = report.markdown(lines, "iou")
    assert "nan" not in text


def test_latex_table_has_the_asked_columns_and_marks_the_front(
    tmp_path: pathlib.Path,
) -> None:
    rows = [
        *FIXTURE,
        {
            **_row("dino", "nyuv2-val", 0.47, 91.0),
            "metrics": {"iou": 0.47, "precision": 0.75},
        },
    ]
    runs = report.latest(report.load(_log(tmp_path, rows)), threads=2)
    text = report.latex(
        runs,
        "floor",
        [("iou", "nyuv2-val"), ("precision", "nyuv2-val"), ("iou", "sim:v9")],
        latency_from="nyuv2-val",
        names={"dino": "DINOv2-S"},
    )
    lines = text.splitlines()
    assert lines[0].startswith("\\begin{tabular}")
    header = next(x for x in lines if x.startswith("Model"))
    assert "IoU nyuv2-val" in header and "Precision nyuv2-val" in header
    assert "IoU v9" in header and "p50" in header
    body = [
        x for x in lines if x.endswith("\\\\") and not x.startswith("Model")
    ]
    assert len(body) == 3
    # Best first on the first column; the front marked with a dagger.
    assert body[0].startswith(
        "DINOv2-S$^\\dagger$ & 0.470 & 0.750 & 0.960 & 91"
    )
    assert body[1].startswith("segformer & 0.370 & -- & 0.990 & 134")
    assert body[2].startswith("classical$^\\dagger$ & 0.330 & -- & --")


def test_latex_leaves_out_a_candidate_with_nothing_in_any_column(
    tmp_path: pathlib.Path,
) -> None:
    # A sweep run scored only on another dataset would be a row of dashes.
    rows = [*FIXTURE, _row("segformer@154", "sim:v7", 0.98, 40.0)]
    runs = report.latest(report.load(_log(tmp_path, rows)), threads=2)
    text = report.latex(
        runs, "floor", [("iou", "nyuv2-val")], latency_from="nyuv2-val"
    )
    assert "segformer@154" not in text
    assert "classical" in text


def test_dataset_labels_drop_the_folder_path() -> None:
    assert report.dataset_label("sim:data/sim/v10/val") == "v10 val"
    assert report.dataset_label("nyuv2-val") == "nyuv2-val"
    assert (
        report.dataset_label("coco:data/coco-people/val") == "coco-people val"
    )


def test_latency_comes_only_from_the_clean_runs_when_given(
    tmp_path: pathlib.Path,
) -> None:
    # Accuracy from the newest run; latency from a separate log of runs
    # made in one cool session, so a noisy rerun can't replace it.
    accuracy = report.latest(
        report.load(
            _log(
                tmp_path,
                [
                    _row("dino", "nyuv2-val", 0.47, 109.0),
                    _row("seg", "nyuv2-val", 0.37, 139.0),
                ],
            )
        ),
        threads=2,
    )
    clean_log = tmp_path / "clean.jsonl"
    clean_log.write_text(
        json.dumps(_row("dino", "nyuv2-val", 0.40, 82.0)) + "\n"
    )
    clean = report.latest(report.load(clean_log), threads=2)
    merged = {r.candidate: r for r in report.with_latency(accuracy, clean)}
    assert merged["dino"].metrics["iou"] == 0.47  # accuracy kept
    assert (merged["dino"].p50_ms, merged["dino"].p95_ms) == (82.0, 164.0)
    # No clean run: no latency at all, rather than the noisy one.
    assert merged["seg"].p50_ms is None and merged["seg"].p95_ms is None


HOLES = {
    "v10": [(0.5, 0.91), (1.0, 0.40), (1.5, 0.63)],
    "drops": [(0.5, 0.17), (1.0, 0.08), (1.5, 0.14)],
}


def test_by_distance_draws_one_line_per_series_in_percent() -> None:
    ax = report.plot_by_distance(HOLES, "hole called floor").axes[0]
    drawn = {
        line.get_label(): (
            np.asarray(line.get_xdata(), float).tolist(),
            np.asarray(line.get_ydata(), float).tolist(),
        )
        for line in ax.get_lines()
    }
    # approx: 100 * 0.14 is one rounding step off 14.
    assert drawn == {
        "v10": ([0.5, 1.0, 1.5], pytest.approx([91.0, 40.0, 63.0])),
        "drops": ([0.5, 1.0, 1.5], pytest.approx([17.0, 8.0, 14.0])),
    }


def test_by_distance_names_each_series_and_spans_the_whole_share() -> None:
    ax = report.plot_by_distance(HOLES, "hole called floor").axes[0]
    legend = ax.get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["v10", "drops"]
    assert ax.get_ylim() == (0.0, 100.0)  # a share, so the whole range
    markers = {line.get_marker() for line in ax.get_lines()}
    assert len(markers) == 2  # apart in greyscale print too


RUNS = {"run 1": (6.70, 3.15), "run 2": (5.40, 1.90), "run 3": (4.60, 1.90)}


def test_paired_draws_each_series_from_its_first_value_to_its_second() -> None:
    ax = report.plot_paired(RUNS, ("off", "on"), "bumps").axes[0]
    drawn = {
        line.get_label(): np.asarray(line.get_ydata(), float).tolist()
        for line in ax.get_lines()
    }
    assert drawn == {name: list(pair) for name, pair in RUNS.items()}
    assert [t.get_text() for t in ax.get_xticklabels()] == ["off", "on"]


def test_paired_names_each_line_at_its_end_and_starts_at_zero() -> None:
    ax = report.plot_paired(RUNS, ("off", "on"), "bumps").axes[0]
    assert {t.get_text() for t in ax.texts} == set(RUNS)
    assert ax.get_ylim()[0] == 0.0  # counts, so the axis starts at zero


def test_paired_sets_the_emphasised_series_apart() -> None:
    series = {**RUNS, "pooled": (5.57, 2.32)}
    ax = report.plot_paired(
        series, ("off", "on"), "bumps", emphasis="pooled"
    ).axes[0]
    widths = {line.get_label(): line.get_linewidth() for line in ax.get_lines()}
    assert widths["pooled"] > max(widths[name] for name in RUNS)


def test_paired_keeps_names_apart_when_values_tie() -> None:
    # Runs 2 and 3 both end at 1.90.
    fig = report.plot_paired(RUNS, ("off", "on"), "bumps")
    fig.draw_without_rendering()
    boxes = [t.get_window_extent() for t in fig.axes[0].texts]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert not a.overlaps(b)


def test_paired_names_stay_centred_on_their_lines() -> None:
    # Pushing ties apart moves the names, but the group stays centred on
    # the values, so no name ends up far above its own line.
    ends = {name: pair[1] for name, pair in RUNS.items()}
    placed = dict(report._spread(ends, gap=0.5))
    shifts = [placed[name] - y for name, y in ends.items()]
    assert sum(shifts) == pytest.approx(0.0)
