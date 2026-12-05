"""Tests for minifsd.data.real_labels: the labelling tool's logic (P3)."""

import pathlib

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from minifsd.data import boxes, real_labels


def test_clicks_add_undo_and_reset() -> None:
    clicks = real_labels.Clicks()
    assert clicks.empty
    clicks.add(10.0, 20.0, floor=True)
    clicks.add(30.0, 40.0, floor=False)
    np.testing.assert_array_equal(clicks.points, [[10, 20], [30, 40]])
    np.testing.assert_array_equal(clicks.labels, [1, 0])  # SAM: 1 is "this"
    clicks.undo()
    np.testing.assert_array_equal(clicks.points, [[10, 20]])
    clicks.reset()
    assert clicks.empty
    clicks.undo()  # undo with nothing to undo is harmless
    assert clicks.empty


def test_a_big_photo_is_shrunk_to_fit_the_window_and_never_enlarged() -> None:
    view = real_labels.View.fit(4080, 3072, max_width=1600, max_height=1000)
    assert view.width <= 1600 and view.height <= 1000
    assert view.width == pytest.approx(4080 * view.scale, abs=1)
    small = real_labels.View.fit(320, 240, max_width=1600, max_height=1000)
    assert small.scale == 1.0


@given(st.floats(0, 4079), st.floats(0, 3071))
def test_window_and_photo_coordinates_round_trip(x: float, y: float) -> None:
    view = real_labels.View.fit(4080, 3072, max_width=1600, max_height=1000)
    u, v = view.to_window(x, y)
    assert view.to_photo(u, v) == pytest.approx((x, y), abs=1e-6)


@given(
    st.floats(-50, 450),
    st.floats(-50, 350),
    st.floats(-50, 450),
    st.floats(-50, 350),
)
def test_a_drag_in_any_direction_gives_a_box_inside_the_photo(
    x0: float, y0: float, x1: float, y1: float
) -> None:
    box = real_labels.box_from_drag(x0, y0, x1, y1, 400, 300, "door")
    if box is None:  # too small once clipped: a stray click, not a box
        return
    assert box.category == "door"
    assert box.x >= 0 and box.x + box.w <= 400
    assert box.y >= 0 and box.y + box.h <= 300
    assert box.w >= real_labels.MIN_SIDE and box.h >= real_labels.MIN_SIDE


def test_a_click_without_a_drag_is_no_box() -> None:
    assert real_labels.box_from_drag(50, 50, 51, 52, 400, 300, "door") is None


def test_the_best_scoring_proposal_is_kept() -> None:
    logits = np.full((3, 4, 5), -1.0, np.float32)
    logits[1, :2] = 2.0  # proposal 1: the top half
    mask = real_labels.best_mask(logits, np.array([0.2, 0.9, 0.5]))
    assert mask.dtype == bool and mask.shape == (4, 5)
    assert mask[:2].all() and not mask[2:].any()


def _photo(tmp_path: pathlib.Path, name: str = "IMG_0001.jpg") -> pathlib.Path:
    path = tmp_path / name
    cv2.imwrite(str(path), np.zeros((30, 40, 3), np.uint8))
    return path


def test_labels_round_trip_and_the_mask_is_binary_and_full_size(
    tmp_path: pathlib.Path,
) -> None:
    photo = _photo(tmp_path)
    floor = np.zeros((30, 40), bool)
    floor[20:] = True
    found = [boxes.Box2D("door", "door_0", 5, 2, 10, 20, 200)]
    real_labels.save(photo, real_labels.Labels(floor, found))
    stored = cv2.imread(str(real_labels.mask_path(photo)), cv2.IMREAD_UNCHANGED)
    assert stored is not None
    assert stored.shape == (30, 40)
    assert set(np.unique(stored)) <= {0, 255}
    back = real_labels.load(photo)
    assert back is not None
    np.testing.assert_array_equal(back.floor, floor)
    assert back.boxes == found


def test_a_mask_of_the_wrong_size_is_refused(tmp_path: pathlib.Path) -> None:
    photo = _photo(tmp_path)
    with pytest.raises(ValueError):
        real_labels.save(
            photo, real_labels.Labels(np.zeros((10, 10), bool), [])
        )


def test_finished_photos_are_skipped_on_resume(tmp_path: pathlib.Path) -> None:
    done = _photo(tmp_path, "IMG_0001.jpg")
    todo = _photo(tmp_path, "IMG_0002.jpg")
    real_labels.save(done, real_labels.Labels(np.zeros((30, 40), bool), []))
    # Label files never count as photos themselves.
    assert real_labels.photos(tmp_path) == [done, todo]
    assert real_labels.unlabelled(tmp_path) == [todo]


# Zoom and pan (P3, after the hand test: OpenCV's window has no pinch zoom).
W, H = 4624, 3472  # the Pixel's photos


def _fit() -> real_labels.View:
    return real_labels.View.fit(W, H, max_width=1600, max_height=1000)


def _inside(view: real_labels.View) -> bool:
    """The window shows only the photo, never past its edges."""
    x0, y0 = view.to_photo(0, 0)
    x1, y1 = view.to_photo(view.width, view.height)
    eps = 1e-6
    return x0 >= -eps and y0 >= -eps and x1 <= W + eps and y1 <= H + eps


def test_zooming_in_keeps_the_point_under_the_mouse() -> None:
    view = _fit()
    u, v = view.width / 2, view.height / 2
    before = view.to_photo(u, v)
    zoomed = view.zoomed(2.0, u, v)
    assert zoomed.scale == pytest.approx(2 * view.scale)
    assert zoomed.to_photo(u, v) == pytest.approx(before)
    assert (zoomed.width, zoomed.height) == (view.width, view.height)


@given(
    st.lists(
        st.tuples(
            st.sampled_from(["zoom", "pan"]),
            st.floats(0.25, 4.0),
            st.floats(-2000, 2000),
            st.floats(-2000, 2000),
        ),
        max_size=12,
    ),
    st.floats(0, W - 1),
    st.floats(0, H - 1),
)
def test_any_zoom_and_pan_stays_inside_the_photo_and_round_trips(
    moves: list[tuple[str, float, float, float]], x: float, y: float
) -> None:
    view = fit = _fit()
    for kind, factor, a, b in moves:
        if kind == "zoom":
            u, v = abs(a) % view.width, abs(b) % view.height
            view = view.zoomed(factor, u, v)
        else:
            view = view.panned(a, b)
        assert _inside(view)
        # Never smaller than the whole photo, never past 1 photo pixel per
        # screen pixel.
        assert fit.scale - 1e-9 <= view.scale <= real_labels.MAX_SCALE + 1e-9
    u, v = view.to_window(x, y)
    assert view.to_photo(u, v) == pytest.approx((x, y), abs=1e-6)


def test_zooming_all_the_way_out_shows_the_whole_photo_again() -> None:
    view = _fit().zoomed(3.0, 100, 100).panned(400, 300)
    out = view.zoomed(0.01, 50, 50)
    assert out.to_photo(0, 0) == pytest.approx((0.0, 0.0))
    assert out.scale == pytest.approx(_fit().scale)


# Each pixel holds its own photo x and y, so what the window shows can be
# checked against to_photo. Built once: it is a full-size photo.
_YS, _XS = np.mgrid[0:H, 0:W].astype(np.float32)
COORDS = np.stack([_XS, _YS], axis=2)


# Each example resizes a full-size photo, so the default deadline is too short.
@settings(deadline=None, max_examples=25)
@given(st.floats(1.0, 3.5), st.floats(0, 1), st.floats(0, 1))
def test_the_window_shows_the_photo_pixels_it_maps_to(
    zoom: float, fu: float, fv: float
) -> None:
    photo = COORDS
    view = _fit().zoomed(zoom, fu * 1000, fv * 700)
    shown = view.crop(photo)
    assert shown.shape == (view.height, view.width, 2)
    for u, v in ((10, 10), (view.width // 2, view.height // 2)):
        x, y = view.to_photo(u + 0.5, v + 0.5)  # the window pixel's centre
        # Within 2 window pixels: resizing blends neighbouring pixels.
        assert abs(shown[v, u, 0] - x) <= 2 / view.scale
        assert abs(shown[v, u, 1] - y) <= 2 / view.scale
