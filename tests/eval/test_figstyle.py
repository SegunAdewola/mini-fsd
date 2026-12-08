"""Tests for minifsd.eval.figstyle: the report's plots match the paper (R6).

The paper is set in Times at 10 pt in 3.5 in columns. A plot drawn wider
and shrunk to fit prints its text smaller than the captions, and in a
different face, so the plots are drawn at the column's width in the
paper's face.
"""

import numpy as np
import pytest
from matplotlib import figure as mpl_figure

from minifsd.eval import figstyle, report, stack


def _texts(fig: mpl_figure.Figure) -> list[str]:
    """The font of every piece of text the figure draws."""
    fig.draw_without_rendering()  # tick labels exist only once drawn
    ax = fig.axes[0]
    texts = [
        *ax.texts,
        ax.xaxis.label,
        ax.yaxis.label,
        *ax.get_xticklabels(),
        *ax.get_yticklabels(),
    ]
    return [t.get_fontname() for t in texts if t.get_text()]


def _front() -> mpl_figure.Figure:
    lines = [
        report.Line("classical", {"nyuv2-val": 0.33}, 3.0, 4.0, True),
        report.Line("dino", {"nyuv2-val": 0.47}, 91.0, 95.0, True),
        report.Line("segformer", {"nyuv2-val": 0.37}, 134.0, 140.0, False),
    ]
    return report.plot(lines, "iou", "nyuv2-val")


def _stack() -> mpl_figure.Figure:
    run = {"variant": "picked", "p50_ms": 53.0, "p95_ms": 59.0}
    return stack.plot([{**run, "parallel": True}, {**run, "parallel": False}])


def test_plots_are_drawn_at_the_columns_width() -> None:
    for fig in (_front(), _stack()):
        assert fig.get_figwidth() == figstyle.COLUMN_IN


def test_plots_use_the_papers_serif_face_throughout() -> None:
    for fig in (_front(), _stack()):
        fonts = _texts(fig)
        assert fonts and set(fonts) == {figstyle.FACE}


def test_the_style_does_not_leak_into_later_figures() -> None:
    _front()
    plain = mpl_figure.Figure()
    assert plain.text(0, 0, "x").get_fontname() != figstyle.FACE


def test_the_front_is_marked_by_its_points_not_a_line() -> None:
    # Only the budget is a line, and it is vertical.
    ax = _front().axes[0]
    for line in ax.get_lines():
        xs = np.asarray(line.get_xdata(), float)
        assert np.all(xs == xs[0])


def test_the_distance_plot_is_styled_too() -> None:
    fig = report.plot_by_distance({"v10": [(0.5, 0.9)]}, "share")
    assert fig.get_figwidth() == figstyle.COLUMN_IN
    assert set(_texts(fig)) == {figstyle.FACE}


def test_the_paired_plot_is_styled_too() -> None:
    fig = report.plot_paired({"run 1": (6.7, 3.2)}, ("off", "on"), "bumps")
    assert fig.get_figwidth() == figstyle.COLUMN_IN
    assert set(_texts(fig)) == {figstyle.FACE}


def test_the_text_width_spans_both_columns_and_the_gap() -> None:
    # IEEEtran: two 3.5 in columns and a 0.16 in gap, 516 pt in all.
    assert pytest.approx(2 * figstyle.COLUMN_IN + 0.16) == figstyle.TEXT_IN
