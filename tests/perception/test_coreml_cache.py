"""Tests for CoreML's compiled-model cache in minifsd.perception.onnx_models.

CoreML takes about 2 minutes to compile the floor model each time a session
loads it (E6.6); ONNX Runtime can keep the compiled model in a folder. Its
own cache key comes from the model's path, so a model re-exported to the same
path would silently run the old compile. The folder is named after a hash of
the file's contents instead.
"""

import importlib.util
import pathlib
from typing import Any

import pytest

from minifsd.perception import onnx_models

# The session tests patch onnxruntime, which the core env (CI's) lacks; the
# default and cv envs have it. A mark, not importorskip, as in
# test_onnx_models.py, so the hash test above still runs everywhere.
needs_onnxruntime = pytest.mark.skipif(
    importlib.util.find_spec("onnxruntime") is None,
    reason="needs onnxruntime (the default or cv env)",
)


def _model(folder: pathlib.Path, name: str, content: bytes) -> pathlib.Path:
    path = folder / name
    path.write_bytes(content)
    return path


def test_the_cache_folder_follows_the_files_contents(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "cache"
    a = _model(tmp_path, "a.onnx", b"model one")
    same = _model(tmp_path, "copy.onnx", b"model one")
    folder = onnx_models.coreml_cache(a, root)
    assert folder.parent == root
    assert onnx_models.coreml_cache(same, root) == folder
    a.write_bytes(b"model two")  # re-exported to the same path
    assert onnx_models.coreml_cache(a, root) != folder


class _Spy:
    """Stands in for onnxruntime.InferenceSession and keeps its arguments."""

    calls: list[Any] = []

    def __init__(self, path: str, options: object, providers: Any) -> None:
        _Spy.calls.append(providers)


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> type[_Spy]:
    import onnxruntime

    _Spy.calls = []
    monkeypatch.setattr(onnxruntime, "InferenceSession", _Spy)
    return _Spy


@needs_onnxruntime
def test_a_coreml_session_keeps_its_compile_in_the_cache(
    tmp_path: pathlib.Path, spy: type[_Spy]
) -> None:
    path = _model(tmp_path, "m.onnx", b"model")
    root = tmp_path / "cache"
    onnx_models.session(path, 2, coreml=True, cache=root)
    [(name, options), cpu] = spy.calls[0]
    assert (name, cpu) == ("CoreMLExecutionProvider", "CPUExecutionProvider")
    folder = onnx_models.coreml_cache(path, root)
    assert options["ModelCacheDirectory"] == str(folder)
    assert folder.is_dir()


@needs_onnxruntime
def test_without_a_cache_or_without_coreml_nothing_is_kept(
    tmp_path: pathlib.Path, spy: type[_Spy]
) -> None:
    path = _model(tmp_path, "m.onnx", b"model")
    onnx_models.session(path, 2, coreml=True)
    [(_, options), _] = spy.calls[0]
    assert "ModelCacheDirectory" not in options
    onnx_models.session(path, 2, coreml=False, cache=tmp_path / "cache")
    assert spy.calls[1] == ["CPUExecutionProvider"]
    assert not (tmp_path / "cache").exists()
