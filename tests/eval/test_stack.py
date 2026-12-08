"""Tests for minifsd.eval.stack: the whole Pipeline's time per frame."""

import time

import numpy as np

from minifsd.eval import stack

NAP = 0.02  # seconds


def test_every_frame_after_the_warmup_is_timed() -> None:
    seen: list[int] = []

    def see(rgb: np.ndarray) -> None:
        seen.append(int(rgb[0, 0, 0]))
        time.sleep(NAP)

    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(5)]
    ms = stack.time_frames(see, frames, warmup=2)
    assert seen == [0, 1, 0, 1, 2, 3, 4]  # 2 warmup frames, then all 5
    assert len(ms) == 5
    assert min(ms) >= NAP * 1000  # a sleep is never shorter than asked


def test_the_summary_gives_p50_and_p95() -> None:
    p50, p95 = stack.summary([float(i) for i in range(1, 101)])
    assert p50 == 50.5
    assert 95.0 <= p95 <= 96.0


def _row(variant: str, parallel: bool, p50: float) -> dict[str, object]:
    return {
        "variant": variant,
        "parallel": parallel,
        "label": "e6.6-alternating",
        "p50_ms": p50,
        "p95_ms": p50 * 1.1,
    }


RUNS = [
    _row("fp32", False, 290.0),
    _row("picked", True, 52.8),
    _row("picked", False, 93.4),
    _row("picked", True, 64.7),
]


def test_the_plot_has_one_row_per_setup() -> None:
    ax = stack.plot(RUNS).axes[0]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert sorted(labels) == sorted(stack.SETUP_NAMES.values())


def test_the_plot_has_one_dot_per_run() -> None:
    ax = stack.plot(RUNS).axes[0]
    dots = sum(np.asarray(c.get_offsets()).shape[0] for c in ax.collections)
    assert dots == len(RUNS)


def test_the_plot_marks_the_budget() -> None:
    ax = stack.plot(RUNS, budget_ms=50.0).axes[0]
    xs = [np.asarray(line.get_xdata(), float) for line in ax.get_lines()]
    verticals = [float(x[0]) for x in xs if np.all(x == x[0])]
    assert 50.0 in verticals


class _Clock:
    """A clock that moves only when a frame runs, so timing is exact."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_heat_runs_frames_back_to_back_for_the_time_asked() -> None:
    # 1/16 s is exact in binary, so 8 frames fill 0.5 s with no rounding.
    step = 0.0625
    clock = _Clock()
    seen: list[int] = []

    def see(rgb: np.ndarray) -> None:
        seen.append(int(rgb[0, 0, 0]))
        clock.now += step

    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(3)]
    p50s = stack.heat(see, frames, seconds=0.5, every=0.25, clock=clock)
    assert clock.now == 0.5  # stops as soon as the time is up
    assert seen == [0, 1, 2, 0, 1, 2, 0, 1]  # cycles through the frames
    assert p50s == [62.5, 62.5]  # one p50 per 0.25 s stretch, in ms
