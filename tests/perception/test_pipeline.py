"""Tests for minifsd.perception.pipeline: one camera frame to obstacles.

The models are fakes that return a scene's truth, so these test the joining
(scale, projection, boxes), not the models.
"""

import time
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from minifsd.eval import depth_align, detection
from minifsd.geometry import frames
from minifsd.perception import obstacles, pipeline

K = frames.intrinsics_from_fovy(320, 240, 50.0)  # as in conftest.py
FALLBACK = depth_align.Fit(scale=0.5, shift=0.1)
H = 0.5  # camera height, m
RGB = np.zeros((K.height, K.width, 3), dtype=np.uint8)  # the fakes ignore it

Room = Callable[..., tuple[np.ndarray, np.ndarray]]
Pose = Callable[..., tuple[np.ndarray, np.ndarray]]


def _box(
    category: str, bottom: float, score: float = 0.9
) -> detection.Detection:
    return detection.Detection(
        category, 140.0, bottom - 60.0, 40.0, 60.0, score
    )


def _run(
    depth: np.ndarray,
    floor: np.ndarray,
    boxes: list[detection.Detection],
    rotation: np.ndarray,
    translation: np.ndarray,
) -> pipeline.Seen:
    see = pipeline.Pipeline(
        floor=lambda rgb: floor,
        depth=lambda rgb: 2.0 / depth + 0.3,  # relative: unknown scale, shift
        detect=lambda rgb: boxes,
        fallback=FALLBACK,
    )
    return see(RGB, K, rotation, translation)


def test_a_box_becomes_points_where_its_bottom_meets_the_floor(
    make_pose: Pose,
) -> None:
    rotation, translation = make_pose(H, 0.0)
    box = _box("person", bottom=200.0)
    points = pipeline.box_points([box], K, rotation, translation)
    assert len(points) > 0
    # A level camera at H sees the floor at row v at H fy / (v - cy) ahead.
    ahead = H * K.fy / (200.0 - K.cy)
    np.testing.assert_allclose(points[:, 0], ahead, rtol=1e-6)
    # Across the box's width: columns 140 to 180 lie left of centre (159.5)
    # to right of it, so base y (left is positive) spans both signs.
    assert points[:, 1].min() < 0.0 < points[:, 1].max()
    # float32 points, so compare at float32's precision.
    levels = sorted({round(float(z), 5) for z in points[:, 2]})
    assert levels == pytest.approx(pipeline.COLUMN_HEIGHTS, abs=1e-5)
    heights = points[:, 2]
    assert heights.min() >= obstacles.MIN_HEIGHT
    assert heights.max() <= obstacles.MAX_HEIGHT


@pytest.mark.parametrize(
    "box",
    [
        _box("door", bottom=200.0),
        _box("room_sign", bottom=200.0),
        _box("person", bottom=200.0, score=0.1),  # too unsure
        _box("person", bottom=100.0),  # bottom above the horizon
    ],
)
def test_doors_signs_weak_boxes_and_floating_boxes_add_no_points(
    make_pose: Pose, box: detection.Detection
) -> None:
    rotation, translation = make_pose(H, 0.0)
    assert len(pipeline.box_points([box], K, rotation, translation)) == 0


def test_an_empty_room_has_no_obstacles(
    make_room: Room, make_pose: Pose
) -> None:
    depth, floor = make_room(H, 0.1, 8.0)  # the wall is beyond MAX_RANGE
    seen = _run(depth, floor, [], *make_pose(H, 0.1))
    assert seen.metric.from_floor
    assert len(seen.points) == 0


def test_a_wall_ahead_is_found_at_its_distance_from_relative_depth(
    make_room: Room, make_pose: Pose
) -> None:
    depth, floor = make_room(H, 0.1, 3.0)
    seen = _run(depth, floor, [], *make_pose(H, 0.1))
    assert seen.metric.from_floor
    assert len(seen.points) > 0
    np.testing.assert_allclose(seen.points[:, 0], 3.0, rtol=0.02)


def test_a_person_box_adds_its_points_to_the_cloud(
    make_room: Room, make_pose: Pose
) -> None:
    depth, floor = make_room(H, 0.1, 8.0)
    rotation, translation = make_pose(H, 0.1)
    box = _box("person", bottom=200.0)
    seen = _run(depth, floor, [box], rotation, translation)
    expected = pipeline.box_points([box], K, rotation, translation)
    assert seen.boxes == [box]
    assert len(seen.points) == len(expected) > 0


def test_an_adjust_hook_changes_the_depth_points(
    make_room: Room, make_pose: Pose
) -> None:
    # The depth_scale fault: a wall 3 m off read as 0.8 times as far.
    depth, floor = make_room(H, 0.1, 3.0)
    see = pipeline.Pipeline(
        floor=lambda rgb: floor,
        depth=lambda rgb: 2.0 / depth + 0.3,
        detect=lambda rgb: [],
        fallback=FALLBACK,
    )
    rotation, translation = make_pose(H, 0.1)
    plain = see(RGB, K, rotation, translation)
    seen = see(RGB, K, rotation, translation, adjust=lambda d: d * 0.8)
    np.testing.assert_allclose(seen.metric.depth, plain.metric.depth * 0.8)
    # Each point moves 0.8 of the way along its ray from the camera, 0.5 m
    # up. So the floor rises to a sheet at 0.5 * 0.2 = 0.1 m, above
    # MIN_HEIGHT: false obstacles everywhere, as a bad scale fit would give.
    z = seen.points[:, 2]
    sheet = np.isclose(z, 0.1, atol=1e-3)
    assert sheet.any()
    # The rest is the wall, now 2.4 m off instead of 3.
    wall = seen.points[~sheet]
    assert len(wall) > 0
    np.testing.assert_allclose(wall[:, 0], 2.4, rtol=0.02)


def test_an_adjust_hook_leaves_the_box_points_alone(
    make_room: Room, make_pose: Pose
) -> None:
    # Boxes are placed on the floor, not by depth, so a bad depth scale
    # doesn't move them. The wall stays past MAX_RANGE even scaled.
    depth, floor = make_room(H, 0.1, 8.0)
    rotation, translation = make_pose(H, 0.1)
    box = _box("person", bottom=200.0)
    see = pipeline.Pipeline(
        floor=lambda rgb: floor,
        depth=lambda rgb: 2.0 / depth + 0.3,
        detect=lambda rgb: [box],
        fallback=FALLBACK,
    )
    seen = see(RGB, K, rotation, translation, adjust=lambda d: d * 1.5)
    expected = pipeline.box_points([box], K, rotation, translation)
    np.testing.assert_array_equal(seen.points, expected)


@pytest.mark.parametrize("parallel", [True, False])
def test_both_orders_give_the_same_output(
    make_room: Room, make_pose: Pose, parallel: bool
) -> None:
    depth, floor = make_room(H, 0.1, 3.0)
    rotation, translation = make_pose(H, 0.1)
    box = _box("person", bottom=200.0)
    see = pipeline.Pipeline(
        floor=lambda rgb: floor,
        depth=lambda rgb: 2.0 / depth + 0.3,
        detect=lambda rgb: [box],
        fallback=FALLBACK,
        parallel=parallel,
    )
    seen = see(RGB, K, rotation, translation)
    expected = _run(depth, floor, [box], rotation, translation)
    np.testing.assert_array_equal(seen.floor, expected.floor)
    np.testing.assert_array_equal(seen.metric.depth, expected.metric.depth)
    assert seen.boxes == expected.boxes
    np.testing.assert_array_equal(seen.points, expected.points)


NAP = 0.2  # seconds each fake model takes


def _slow(value: object) -> Callable[[np.ndarray], object]:
    def model(rgb: np.ndarray) -> object:
        time.sleep(NAP)
        return value

    return model


def test_in_parallel_a_frame_takes_less_than_the_sum_of_the_models(
    make_room: Room, make_pose: Pose
) -> None:
    depth, floor = make_room(H, 0.1, 3.0)
    see = pipeline.Pipeline(
        floor=_slow(floor),  # type: ignore[arg-type]
        depth=_slow(2.0 / depth + 0.3),  # type: ignore[arg-type]
        detect=_slow([]),  # type: ignore[arg-type]
        fallback=FALLBACK,
        parallel=True,
    )
    start = time.monotonic()
    see(RGB, K, *make_pose(H, 0.1))
    # Not a tight bound (CI's clock is noisy): one after another can't come
    # in under the sum; at the same time it takes about one NAP.
    assert time.monotonic() - start < 3 * NAP


def test_a_model_that_raises_still_raises_out_of_the_pipeline(
    make_room: Room, make_pose: Pose
) -> None:
    depth, floor = make_room(H, 0.1, 3.0)

    def broken(rgb: np.ndarray) -> list[detection.Detection]:
        raise RuntimeError("the detector broke")

    see = pipeline.Pipeline(
        floor=lambda rgb: floor,
        depth=lambda rgb: 2.0 / depth + 0.3,
        detect=broken,
        fallback=FALLBACK,
        parallel=True,
    )
    with pytest.raises(RuntimeError, match="the detector broke"):
        see(RGB, K, *make_pose(H, 0.1))


@given(st.lists(st.floats(0.0, 1.0)))
def test_confident_keeps_the_boxes_at_or_above_min_score_in_order(
    scores: list[float],
) -> None:
    boxes = [_box("obstacle", 200.0, s) for s in scores]
    kept = pipeline.confident(boxes)
    assert kept == [b for b in boxes if b.score >= pipeline.MIN_SCORE]


def test_confident_keeps_a_box_scored_exactly_min_score() -> None:
    box = _box("door", 200.0, pipeline.MIN_SCORE)
    assert pipeline.confident([box]) == [box]
