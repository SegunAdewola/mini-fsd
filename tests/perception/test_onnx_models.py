"""Tests for ONNX export and the ONNX Runtime floor and depth models (M4.4).

Tiny random models, exported and run on CPU. Needs torch, onnx and
onnxruntime (the cv env):

    pixi run -e cv pytest tests/perception/test_onnx_models.py
"""

from __future__ import annotations  # names below exist only with torch

import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pytest

HAS_EXPORT = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "transformers", "onnx", "onnxscript", "onnxruntime")
)
needs_export = pytest.mark.skipif(
    not HAS_EXPORT, reason="needs torch, onnx and onnxruntime (the cv env)"
)
if HAS_EXPORT:
    import torch

    from minifsd.perception import depth_student as student
    from minifsd.perception import floor_dino, onnx_export, onnx_models
    from minifsd.train import depth_student as train_student
    from minifsd.train import dino as train_dino


def _photo(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)


@needs_export
def test_the_onnx_floor_model_gives_the_torch_models_logits(
    tmp_path: pathlib.Path,
) -> None:
    torch.manual_seed(0)
    model = train_dino.build_model(None).eval()  # tiny, random
    model.save(tmp_path / "floor")
    path = onnx_export.export_floor(tmp_path / "floor", tmp_path / "floor.onnx")
    runtime = onnx_models.OnnxFloor(path, threads=1)
    for seed in (0, 1):
        rgb = _photo(seed)
        x = torch.from_numpy(floor_dino.preprocess(rgb))
        with torch.inference_mode():
            expected = model(x)[0].numpy()
        np.testing.assert_allclose(
            runtime.logits(rgb), expected, rtol=1e-3, atol=1e-4
        )
        mask = runtime.predict(rgb)
        assert mask.shape == (240, 320) and mask.dtype == bool


@needs_export
def test_the_onnx_depth_model_gives_the_torch_models_disparity(
    tmp_path: pathlib.Path,
) -> None:
    torch.manual_seed(0)
    train_student.build_model(None).save_pretrained(tmp_path / "depth")
    path = onnx_export.export_depth(tmp_path / "depth", tmp_path / "depth.onnx")
    runtime = onnx_models.OnnxDepth(path, threads=1)
    reference = student.DepthStudent(tmp_path / "depth")
    for seed in (0, 1):
        rgb = _photo(seed)
        out = runtime.predict(rgb)
        assert out.shape == (240, 320) and out.dtype == np.float32
        np.testing.assert_allclose(
            out, reference.predict(rgb), rtol=1e-3, atol=1e-4
        )


def test_the_runtime_module_loads_without_torch() -> None:
    # The ROS env has no torch (M4.3), and the perception node imports
    # onnx_models there. A fresh interpreter shows what importing it pulls
    # in, whatever this test process has loaded already.
    code = (
        "import sys; import minifsd.perception.onnx_models; "
        "assert 'torch' not in sys.modules, 'imports torch'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _agree(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


@needs_export
def test_an_int8_floor_model_is_quantized_and_stays_close_to_fp32(
    tmp_path: pathlib.Path,
) -> None:
    import onnx

    torch.manual_seed(0)
    train_dino.build_model(None).eval().save(tmp_path / "floor")
    fp32 = onnx_export.export_floor(tmp_path / "floor", tmp_path / "f.onnx")
    int8 = onnx_export.quantize(fp32, tmp_path / "f-int8.onnx")
    # A tiny model can come out larger (the added scales outweigh its few
    # weights), so check the graph: integer products, quantized on the fly.
    ops = {node.op_type for node in onnx.load(str(int8)).graph.node}
    assert "DynamicQuantizeLinear" in ops
    assert ops & {"MatMulInteger", "ConvInteger"}
    a = onnx_models.OnnxFloor(fp32, threads=1)
    b = onnx_models.OnnxFloor(int8, threads=1)
    rgb = _photo(0)
    assert _agree(a.logits(rgb), b.logits(rgb)) > 0.98


@needs_export
def test_an_int8_depth_model_stays_close_to_fp32(
    tmp_path: pathlib.Path,
) -> None:
    torch.manual_seed(0)
    train_student.build_model(None).save_pretrained(tmp_path / "depth")
    fp32 = onnx_export.export_depth(tmp_path / "depth", tmp_path / "d.onnx")
    int8 = onnx_export.quantize(fp32, tmp_path / "d-int8.onnx")
    rgb = _photo(1)
    a = onnx_models.OnnxDepth(fp32, threads=1).predict(rgb)
    b = onnx_models.OnnxDepth(int8, threads=1).predict(rgb)
    assert _agree(a, b) > 0.98


@needs_export
def test_a_coreml_session_puts_coreml_first_and_stays_near_the_cpu(
    tmp_path: pathlib.Path,
) -> None:
    import onnxruntime

    if "CoreMLExecutionProvider" not in onnxruntime.get_available_providers():
        pytest.skip("CoreML runs on macOS only")
    torch.manual_seed(0)
    train_dino.build_model(None).eval().save(tmp_path / "floor")
    path = onnx_export.export_floor(tmp_path / "floor", tmp_path / "f.onnx")
    providers = onnx_models.session(path, 1, coreml=True).get_providers()
    # The CPU stays behind it for any op CoreML can't run.
    assert providers == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    cpu = onnx_models.OnnxFloor(path, threads=1)
    coreml = onnx_models.OnnxFloor(path, threads=1, coreml=True)
    rgb = _photo(0)
    # CoreML may compute in FP16 (logits 0.05 off on the real model, M4.4).
    assert _agree(cpu.logits(rgb), coreml.logits(rgb)) > 0.99


@needs_export
def test_the_floor_model_exports_at_a_smaller_input(
    tmp_path: pathlib.Path,
) -> None:
    # E6.5: fewer patches, less time; the head reads each patch on its own.
    torch.manual_seed(0)
    train_dino.build_model(None).eval().save(tmp_path / "floor")
    path = onnx_export.export_floor(
        tmp_path / "floor", tmp_path / "f.onnx", size=(168, 224)
    )
    runtime = onnx_models.OnnxFloor(path, threads=1)
    assert runtime.logits(_photo(0)).shape == (2, 12, 16)
    assert runtime.predict(_photo(0)).shape == (240, 320)


@needs_export
def test_a_floor_size_off_the_patch_grid_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(ValueError, match="14"):
        onnx_export.export_floor(
            tmp_path / "floor", tmp_path / "f.onnx", size=(170, 224)
        )
