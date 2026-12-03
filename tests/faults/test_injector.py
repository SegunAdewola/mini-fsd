"""Tests for minifsd.faults.injector: perception faults on cue (F1)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from minifsd.faults import injector

START = 5.0
SHAPE = (24, 32, 3)


def _frame(i: int) -> np.ndarray:
    return np.full(SHAPE, i % 256, np.uint8)


def _run(
    fault: injector.Fault, stamps: list[float], lag: float = 0.0
) -> list[tuple[float, np.ndarray]]:
    """Feeds frames in, asking for ready ones `lag` after each arrives."""
    inj = injector.Injector(fault, seed=0)
    out = []
    for i, stamp in enumerate(stamps):
        inj.arrive(stamp, _frame(i))
        out += inj.ready(stamp + lag)
    out += inj.ready(stamps[-1] + 1e6)  # whatever is still held
    return out


STAMPS = st.lists(
    st.floats(0, 20, allow_nan=False), min_size=1, max_size=60
).map(sorted)
KINDS = st.sampled_from(injector.KINDS)


@given(STAMPS)
def test_no_fault_changes_nothing(stamps: list[float]) -> None:
    out = _run(injector.Fault(), stamps)
    assert [s for s, _ in out] == stamps
    for i, (_, rgb) in enumerate(out):
        np.testing.assert_array_equal(rgb, _frame(i))
    depth = np.linspace(0.5, 4.0, 12).reshape(3, 4)
    inj = injector.Injector(injector.Fault())
    np.testing.assert_array_equal(inj.depth(10.0, depth), depth)


@given(STAMPS, KINDS)
def test_before_its_start_every_fault_is_no_fault(
    stamps: list[float], kind: str
) -> None:
    early = [s for s in stamps if s < START] or [0.0]
    fault = injector.Fault(
        kind, start=START, delay=0.5, scale=1.3, drop_rate=0.5
    )
    assert [s for s, _ in _run(fault, early)] == early
    depth = np.ones((3, 4))
    np.testing.assert_array_equal(
        injector.Injector(fault).depth(START - 0.1, depth), depth
    )


@given(STAMPS)
def test_a_blackout_turns_frames_black_from_its_start(
    stamps: list[float],
) -> None:
    out = _run(injector.Fault("blackout", start=START), stamps)
    assert [s for s, _ in out] == stamps  # still on time: only dark
    for i, (stamp, rgb) in enumerate(out):
        assert rgb.shape == SHAPE and rgb.dtype == np.uint8
        if stamp >= START:
            assert not rgb.any()
        else:
            np.testing.assert_array_equal(rgb, _frame(i))


@given(st.floats(0.05, 2.0))
def test_a_delayed_frame_comes_out_late_with_its_own_stamp(
    delay: float,
) -> None:
    inj = injector.Injector(injector.Fault("delay", start=START, delay=delay))
    frame = _frame(7)
    inj.arrive(START + 1.0, frame)
    assert inj.ready(START + 1.0 + delay * 0.99) == []
    [(stamp, rgb)] = inj.ready(START + 1.0 + delay)
    # The stamp is the frame's own, so its age shows the delay downstream.
    assert stamp == START + 1.0
    np.testing.assert_array_equal(rgb, frame)


@given(STAMPS, st.floats(0, 1))
def test_drops_lose_frames_only_after_the_start_and_keep_the_order(
    stamps: list[float], rate: float
) -> None:
    out = [
        s for s, _ in _run(injector.Fault("drop", 0.0, drop_rate=rate), stamps)
    ]
    late = [s for s in stamps if s >= START]
    fault = injector.Fault("drop", start=START, drop_rate=rate)
    kept = [s for s, _ in _run(fault, stamps)]
    assert [s for s in kept if s < START] == [s for s in stamps if s < START]
    assert kept == sorted(kept)
    assert set(kept) <= set(stamps)
    if rate == 0.0:
        assert kept == stamps
    if rate == 1.0:
        assert [s for s in kept if s >= START] == []
        assert out == []
    assert len(kept) >= len(stamps) - len(late)


def test_the_drop_rate_is_kept_over_many_frames() -> None:
    stamps = [START + i * 0.1 for i in range(2000)]
    kept = _run(injector.Fault("drop", start=START, drop_rate=0.3), stamps)
    assert len(kept) / len(stamps) == pytest.approx(0.7, abs=0.04)


@given(st.floats(0.5, 2.0))
def test_a_depth_scale_changes_only_depth_and_only_after_the_start(
    scale: float,
) -> None:
    fault = injector.Fault("depth_scale", start=START, scale=scale)
    depth = np.linspace(0.5, 4.0, 12).reshape(3, 4)
    inj = injector.Injector(fault)
    np.testing.assert_allclose(inj.depth(START, depth), depth * scale)
    np.testing.assert_array_equal(inj.depth(START - 1.0, depth), depth)
    stamps = [START - 1.0, START, START + 1.0]
    out = _run(fault, stamps)
    assert [s for s, _ in out] == stamps
    for i, (_, rgb) in enumerate(out):
        np.testing.assert_array_equal(rgb, _frame(i))


@pytest.mark.parametrize(
    "settings",
    [
        {"kind": "smoke"},
        {"kind": "delay", "delay": -0.1},
        {"kind": "drop", "drop_rate": 1.5},
        {"kind": "depth_scale", "scale": 0.0},
    ],
)
def test_bad_settings_are_refused(settings: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        injector.Fault(**settings)  # type: ignore[arg-type]
