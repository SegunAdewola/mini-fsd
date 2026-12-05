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
