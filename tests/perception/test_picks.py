"""Tests for minifsd.perception.picks: the models the robot runs."""

import importlib.util
import pathlib

import pytest

import minifsd
from minifsd.perception import picks

MODELS = pathlib.Path(minifsd.__file__).resolve().parents[2] / "data/models"


def test_the_picked_variant_is_e6s_and_fp32_is_m48s() -> None:
    picked, fp32 = picks.VARIANTS["picked"], picks.VARIANTS["fp32"]
    assert (picked.floor_file, picked.coreml, picked.parallel) == (
        picks.FLOOR_196,
        True,
        True,
    )
    assert (fp32.floor_file, fp32.coreml, fp32.parallel) == (
        picks.FLOOR_MODEL,
        False,
        False,
    )


def test_an_unknown_variant_is_refused() -> None:
    with pytest.raises(ValueError, match="variant must be one of"):
        picks.build(MODELS, "fastest", threads=2)


@pytest.mark.skipif(
    not (MODELS / picks.FLOOR_MODEL).exists()
    or importlib.util.find_spec("onnxruntime") is None,
    reason="needs the exported ONNX models in data/models and "
    "onnxruntime (the default or cv env)",
)
def test_the_fp32_variant_builds_a_pipeline_that_runs() -> None:
    import numpy as np

    from minifsd.geometry import frames

    see = picks.build(MODELS, "fp32", threads=2)
    k = frames.intrinsics_from_fovy(320, 240, 50.0)
    rgb = np.full((240, 320, 3), 128, np.uint8)
    seen = see(rgb, k, frames.OPTICAL_TO_BASE, np.array([0.0, 0.0, 0.5]))
    assert seen.floor.shape == (240, 320)


def test_the_order_can_be_overridden_and_nothing_else_changes() -> None:
    # The edge timings run the picked models in both orders.
    picked = picks.VARIANTS["picked"]
    assert picks.variant("picked") == picked
    sequential = picks.variant("picked", parallel=False)
    assert sequential.parallel is False
    assert (sequential.floor_file, sequential.coreml) == (
        picked.floor_file,
        picked.coreml,
    )
    with pytest.raises(ValueError, match="variant must be one of"):
        picks.variant("fastest")


def test_the_drops_variant_differs_from_picked_only_in_its_floor() -> None:
    # An ablation: only the floor model changes, so a rerun of the drop
    # runs with it compares like with like.
    picked, drops = picks.VARIANTS["picked"], picks.VARIANTS["picked-drops"]
    assert drops.floor_file == picks.FLOOR_DROPS_196
    assert drops.floor_file != picked.floor_file
    assert (drops.coreml, drops.parallel) == (picked.coreml, picked.parallel)
    assert picks.files("picked-drops")[1:] == picks.files("picked")[1:]
