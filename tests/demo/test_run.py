"""Tests for minifsd.demo.run: a folder of photos in, overlays out."""

import pathlib

import cv2
import numpy as np
import pytest

from minifsd.demo import run
from minifsd.eval import detection

SEEN: list[tuple[int, ...]] = []  # the shapes the fake models were given


def _floor(rgb: np.ndarray) -> np.ndarray:
    SEEN.append(rgb.shape)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[rgb.shape[0] // 2 :] = True
    return mask


def _depth(rgb: np.ndarray) -> np.ndarray:
    # Disparity rising towards the bottom: the floor near the camera.
    h, w = rgb.shape[:2]
    return np.repeat(np.linspace(0.0, 1.0, h, dtype=np.float32), w).reshape(
        h, w
    )


def _detect(rgb: np.ndarray) -> list[detection.Detection]:
    return [
        detection.Detection("door", 10.0, 20.0, 30.0, 40.0, 0.9),
        detection.Detection("obstacle", 0.0, 0.0, 5.0, 5.0, 0.1),  # too low
    ]


FAKES = run.Models(floor=_floor, depth=_depth, detect=_detect)


def _write(path: pathlib.Path, h: int, w: int) -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (h, w, 3), np.uint8)
    image[h // 2 :] = (90, 90, 90)  # a flat grey "floor" in the lower half
    assert cv2.imwrite(str(path), image)


def test_two_images_give_two_overlays_of_the_same_size(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photos, out = tmp_path / "photos", tmp_path / "out"
    photos.mkdir()
    _write(photos / "a.png", 240, 320)
    # Bigger than the working size, like a phone photo, and an upper-case
    # extension, as phones write them.
    _write(photos / "b.JPG", 960, 1280)

    # The real models need data/models; the run is checked with fakes.
    monkeypatch.setattr(run, "load_models", lambda *_: FAKES)
    run.main(["--input", str(photos), "--output", str(out)])

    for name, shape in (("a", (240, 320, 3)), ("b", (960, 1280, 3))):
        for kind in ("overlay", "depth"):
            result = cv2.imread(str(out / f"{name}_{kind}.png"))
            assert result is not None, f"no {kind} for {name}"
            assert result.shape == shape


def test_finds_only_images_in_name_order(tmp_path: pathlib.Path) -> None:
    for name in ("c.jpeg", "a.png", "notes.txt", "b.jpg"):
        (tmp_path / name).touch()
    found = run.find_images(tmp_path)
    assert [p.name for p in found] == ["a.png", "b.jpg", "c.jpeg"]


def test_an_empty_folder_is_an_error(tmp_path: pathlib.Path) -> None:
    with pytest.raises(SystemExit):
        run.main(["--input", str(tmp_path), "--output", str(tmp_path / "o")])


def test_the_models_see_at_most_the_working_size() -> None:
    SEEN.clear()
    out = run.process(np.zeros((960, 1280, 3), np.uint8), FAKES)
    assert max(SEEN[0][:2]) == run.WORKING_SIZE
    assert SEEN[0][1] / SEEN[0][0] == pytest.approx(1280 / 960, rel=0.01)
    assert out.overlay.shape == (960, 1280, 3)


def test_boxes_come_back_at_the_photos_size_and_weak_ones_are_dropped() -> None:
    # 1280 wide is shrunk to 640 for the models, so boxes double on the way
    # back; the 0.1 box is under the costmap's threshold and isn't drawn.
    out = run.process(np.zeros((960, 1280, 3), np.uint8), FAKES)
    assert out.boxes == [
        detection.Detection("door", 20.0, 40.0, 60.0, 80.0, 0.9)
    ]


def test_the_depth_map_is_bright_where_the_scene_is_near() -> None:
    out = run.process(np.zeros((240, 320, 3), np.uint8), FAKES)
    assert out.depth.shape == (240, 320, 3) and out.depth.dtype == np.uint8
    # The fake's disparity rises towards the bottom: nearer, brighter.
    assert out.depth[-5].mean() > out.depth[5].mean()


def test_a_missing_model_file_is_named(tmp_path: pathlib.Path) -> None:
    with pytest.raises(SystemExit, match="floor-dinov2-s-v10@196.onnx"):
        run.load_models(tmp_path, "picked", 2)


def test_a_big_photo_gets_lines_it_can_show() -> None:
    assert run.line_scale(240, 320) == 1.0
    assert run.line_scale(3472, 4624) == pytest.approx(4624 / 640)
