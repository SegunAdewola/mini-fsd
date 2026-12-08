"""One camera frame to obstacle points for the costmap.

The robot's perception, without ROS (ADR 0003). Per frame:

1. the floor model marks floor pixels, the depth model gives relative
   disparity, and the detector gives boxes;
2. the floor fixes the depth's scale for this frame (metric_depth);
3. the metric depth becomes obstacle points (obstacles.obstacle_points), and
   the floor drops out there by height, like any other surface;
4. each confident person or obstacle box adds a short column of points
   where its bottom edge meets the floor (minifsd.geometry.ground).

Step 4 is for what depth handles badly: people, and thin things such as
chair legs, which a 160 x 120 depth map can blur into the floor. A box
whose bottom edge is at or above the horizon can't be on the floor and
adds nothing. Doors and signs are for the mission, not the costmap.

The models are plain functions, so the same pipeline runs on ONNX Runtime
in the ROS node, on torch in a notebook, or on fakes in the tests.
"""

import concurrent.futures
import dataclasses
from collections.abc import Callable, Sequence

import numpy as np

from minifsd.eval import depth_align, detection
from minifsd.geometry import frames, ground
from minifsd.perception import metric_depth, obstacles

Floor = Callable[[np.ndarray], np.ndarray]
Depth = Callable[[np.ndarray], np.ndarray]
Detect = Callable[[np.ndarray], list[detection.Detection]]

COSTMAP_CLASSES = ("person", "obstacle")
# YOLO26n's scores; a box below this is more often a false obstacle (which
# blocks a corridor) than a missed one (which depth may still catch).
MIN_SCORE = 0.4
EDGE_SAMPLES = 5  # points along a box's bottom edge
# Heights of each column, m: inside obstacles' MIN_HEIGHT to MAX_HEIGHT,
# so the costmap's obstacle layer marks them like depth points.
COLUMN_HEIGHTS = (0.1, 0.3, 0.5)


@dataclasses.dataclass(frozen=True)
class Seen:
    """What one frame showed.

    Attributes:
        floor: (H, W) bool floor mask.
        metric: The metric depth and where its scale came from.
        boxes: Every detection, for the mission and RViz.
        points: (N, 3) float32 obstacle points in base_link.
    """

    floor: np.ndarray
    metric: metric_depth.Metric
    boxes: list[detection.Detection]
    points: np.ndarray


def box_points(
    boxes: Sequence[detection.Detection],
    k: frames.Intrinsics,
    rotation: np.ndarray,
    translation: np.ndarray,
    min_score: float = MIN_SCORE,
) -> np.ndarray:
    """Points for the confident person and obstacle boxes, in base_link.

    Args:
        boxes: Detections in image pixels.
        k: The camera's intrinsics.
        rotation: (3, 3) optical frame to base_link (from TF).
        translation: (3,) the camera's position in base_link (from TF).
        min_score: Lowest score that counts.

    Returns:
        (N, 3) float32: for each box, EDGE_SAMPLES floor points along its
        bottom edge, each raised to every COLUMN_HEIGHTS. Points beyond
        obstacles.MAX_RANGE are dropped, as for depth.
    """
    columns = []
    for box in boxes:
        if box.category not in COSTMAP_CLASSES or box.score < min_score:
            continue
        u = np.linspace(box.x, box.x + box.w, EDGE_SAMPLES)
        edge = np.stack([u, np.full_like(u, box.y + box.h)], axis=1)
        feet = ground.floor_points(edge, k, rotation, translation)
        feet = feet[np.isfinite(feet).all(axis=1)]
        feet = feet[np.hypot(feet[:, 0], feet[:, 1]) <= obstacles.MAX_RANGE]
        for z in COLUMN_HEIGHTS:
            columns.append(feet + np.array([0.0, 0.0, z]))
    if not columns:
        return np.zeros((0, 3), np.float32)
    return np.concatenate(columns).astype(np.float32)


def confident(
    boxes: Sequence[detection.Detection],
) -> list[detection.Detection]:
    """The boxes scored at least MIN_SCORE, in order: the ones worth drawing.

    The costmap counts only these, so an overlay that draws the rest shows
    obstacles the robot is ignoring.
    """
    return [b for b in boxes if b.score >= MIN_SCORE]


class Pipeline:
    """The three models and the geometry that joins them."""

    def __init__(
        self,
        floor: Floor,
        depth: Depth,
        detect: Detect,
        fallback: depth_align.Fit,
        min_score: float = MIN_SCORE,
        parallel: bool = False,
    ) -> None:
        """Takes the models as functions of an RGB image.

        Args:
            floor: RGB to (H, W) bool floor mask.
            depth: RGB to (H, W) relative disparity (larger is closer).
            detect: RGB to detections in image pixels.
            fallback: Depth scale to use when the floor can't give one.
            min_score: Lowest box score that adds costmap points.
            parallel: Run the three models at the same time, so a
                frame takes about as long as the slowest. ONNX Runtime lets
                go of Python's GIL while a model runs, so the threads
                overlap. False runs them one after another.
        """
        self._floor = floor
        self._depth = depth
        self._detect = detect
        self._fallback = fallback
        self._min_score = min_score
        # Made once and reused, so no frame pays to start threads.
        self._pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=3, thread_name_prefix="model"
            )
            if parallel
            else None
        )

    def _models(
        self, rgb: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[detection.Detection]]:
        """The floor mask, relative depth and boxes for one frame."""
        if self._pool is None:
            return self._floor(rgb), self._depth(rgb), self._detect(rgb)
        floor = self._pool.submit(self._floor, rgb)
        depth = self._pool.submit(self._depth, rgb)
        boxes = self._pool.submit(self._detect, rgb)
        # result() raises whatever the model raised, here in the caller.
        return floor.result(), depth.result(), boxes.result()

    def __call__(
        self,
        rgb: np.ndarray,
        k: frames.Intrinsics,
        rotation: np.ndarray,
        translation: np.ndarray,
        adjust: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> Seen:
        """Runs one frame.

        Args:
            rgb: (H, W, 3) uint8, the size k describes.
            k: The camera's intrinsics.
            rotation: (3, 3) optical frame to base_link (from TF).
            translation: (3,) the camera's position in base_link (from TF).
            adjust: Applied to the metric depth before it becomes points;
                the depth_scale fault goes in here. Box points are placed
                on the floor, not by depth, so it doesn't move them.

        Returns:
            The floor, the metric depth, the boxes and the obstacle points.
        """
        floor, relative, boxes = self._models(rgb)
        metric = metric_depth.metric_depth(
            relative, floor, k, rotation, translation, self._fallback
        )
        if adjust is not None:
            metric = dataclasses.replace(metric, depth=adjust(metric.depth))
        points = np.concatenate(
            [
                obstacles.obstacle_points(
                    metric.depth, k, rotation, translation
                ),
                box_points(boxes, k, rotation, translation, self._min_score),
            ]
        )
        return Seen(floor, metric, boxes, points)
