"""Tests for minifsd.data.real: the frozen real-photo split (P5).

Floor 15 is validation, floors 14 and 2 are test. The manifest pins each
photo's SHA-256, so a test photo can't be added, swapped or edited after the
split is frozen without the loader refusing it.
"""

import pathlib

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from minifsd.data import real, real_labels

WIDTH, HEIGHT = 80, 60  # 4:3, as the phone's photos are


def _photo(
    folder: pathlib.Path,
    name: str,
    seed: int = 0,
    size: tuple[int, int] = (WIDTH, HEIGHT),
    labelled: bool = True,
) -> pathlib.Path:
    """A random PNG (lossless, so its hash is stable) with a floor mask."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    width, height = size
    path = folder / name
    cv2.imwrite(str(path), rng.integers(0, 256, (height, width, 3), np.uint8))
    if labelled:
        floor = np.zeros((height, width), bool)
        floor[height // 2 :] = True  # the bottom half is floor
        real_labels.save(path, real_labels.Labels(floor, []))
    return path


def _root(tmp_path: pathlib.Path) -> pathlib.Path:
    """Two val photos on floor 15 and two test photos on floor 14."""
    root = tmp_path / "raw"
    _photo(root / "floor-15", "a.png", seed=1)
    _photo(root / "floor-15", "b.png", seed=2)
    _photo(root / "floor-14", "c.png", seed=3)
    _photo(root / "floor-14", "d.png", seed=4)
    return root


def _frozen(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    root = _root(tmp_path)
    manifest = tmp_path / "manifest.json"
    real.write_manifest(real.freeze(root), manifest)
    return root, manifest


def test_freezing_lists_every_labelled_photo_with_its_split_and_hash(
    tmp_path: pathlib.Path,
) -> None:
    root = _root(tmp_path)
    entries = real.freeze(root)
    assert [(e.file, e.floor, e.split) for e in entries] == [
        ("floor-14/c.png", "14", "test"),
        ("floor-14/d.png", "14", "test"),
        ("floor-15/a.png", "15", "val"),
        ("floor-15/b.png", "15", "val"),
    ]
    first = entries[0]
    assert first.sha256 == real.sha256(root / first.file)
    assert len(first.sha256) == 64
    assert (first.width, first.height) == (WIDTH, HEIGHT)


def test_the_manifest_round_trips(tmp_path: pathlib.Path) -> None:
    root, manifest = _frozen(tmp_path)
    assert real.read_manifest(manifest) == real.freeze(root)


def test_freezing_refuses_a_floor_with_unlabelled_photos(
    tmp_path: pathlib.Path,
) -> None:
    root = _root(tmp_path)
    _photo(root / "floor-14", "e.png", seed=5, labelled=False)
    with pytest.raises(ValueError, match="unlabelled"):
        real.freeze(root)


def test_freezing_refuses_photos_of_different_sizes(
    tmp_path: pathlib.Path,
) -> None:
    root = _root(tmp_path)
    _photo(root / "floor-15", "e.png", seed=5, size=(60, 80))  # portrait
    with pytest.raises(ValueError, match="size"):
        real.freeze(root)


def test_val_loads_without_a_manifest(tmp_path: pathlib.Path) -> None:
    root = _root(tmp_path)
    samples = list(real.load(root, "val", manifest=None, size=(40, 30)))
    assert [s.index for s in samples] == [0, 1]
    for s in samples:
        assert s.rgb.shape == (30, 40, 3) and s.rgb.dtype == np.uint8
        assert s.floor.shape == (30, 40) and s.floor.dtype == bool
        assert s.labeled.all()
        assert s.floor[-1].all() and not s.floor[0].any()


def test_val_skips_photos_not_yet_labelled(tmp_path: pathlib.Path) -> None:
    # Labelling is still going on while the floor models are picked.
    root = _root(tmp_path)
    _photo(root / "floor-15", "e.png", seed=5, labelled=False)
    assert len(list(real.load(root, "val", manifest=None))) == 2


def test_test_loads_the_frozen_photos(tmp_path: pathlib.Path) -> None:
    root, manifest = _frozen(tmp_path)
    samples = list(real.load(root, "test", manifest))
    assert len(samples) == 2


def test_test_needs_a_manifest(tmp_path: pathlib.Path) -> None:
    root = _root(tmp_path)
    with pytest.raises(ValueError, match="manifest"):
        list(real.load(root, "test", manifest=None))


def test_a_test_photo_added_after_freezing_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    root, manifest = _frozen(tmp_path)
    _photo(root / "floor-14", "e.png", seed=5)
    with pytest.raises(ValueError, match="not in the manifest"):
        list(real.load(root, "test", manifest))


def test_a_test_photo_on_a_new_floor_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    # Floor 2 is shot after floors 15 and 14 are frozen: it must be frozen
    # too before it can count.
    root, manifest = _frozen(tmp_path)
    _photo(root / "floor-02", "f.png", seed=6)
    with pytest.raises(ValueError, match="not in the manifest"):
        list(real.load(root, "test", manifest))


def test_a_changed_test_photo_is_refused(tmp_path: pathlib.Path) -> None:
    root, manifest = _frozen(tmp_path)
    _photo(root / "floor-14", "c.png", seed=99)  # same name, new pixels
    with pytest.raises(ValueError, match="changed"):
        list(real.load(root, "test", manifest))


def test_a_missing_test_photo_is_refused(tmp_path: pathlib.Path) -> None:
    root, manifest = _frozen(tmp_path)
    (root / "floor-14" / "d.png").unlink()
    with pytest.raises(FileNotFoundError, match="d.png"):
        list(real.load(root, "test", manifest))


def test_an_unknown_split_is_refused(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="split"):
        list(real.load(_root(tmp_path), "train", manifest=None))


@settings(deadline=None, max_examples=25)
@given(
    st.integers(0, HEIGHT),
    st.integers(16, WIDTH),
    st.integers(12, HEIGHT),
)
def test_a_shrunk_mask_stays_binary_and_keeps_the_floors_share(
    rows: int, width: int, height: int
) -> None:
    floor = np.zeros((HEIGHT, WIDTH), bool)
    floor[HEIGHT - rows :] = True
    small = real.shrink_mask(floor, (width, height))
    assert small.shape == (height, width) and small.dtype == bool
    # Shrinking moves the floor's edge by at most one output row.
    assert abs(small.mean() - floor.mean()) <= 1 / height + 1e-9


def test_the_freeze_command_writes_the_manifest_and_counts_floors(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _root(tmp_path)
    manifest = tmp_path / "manifest.json"
    real.main(["--root", str(root), "--out", str(manifest)])
    assert real.read_manifest(manifest) == real.freeze(root)
    out = capsys.readouterr().out
    assert "floor 14 (test): 2" in out and "floor 15 (val): 2" in out
