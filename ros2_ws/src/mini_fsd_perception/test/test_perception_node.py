"""Smoke tests for perception_node: camera in, obstacle cloud out.

A probe node plays the camera: it publishes the camera's static transform,
camera_info, a depth image of a wall 3 m ahead and an RGB frame. The
geometry and the pipeline are tested in tests/perception (no ROS); this
checks the wiring and frames, with source:=truth (sim depth) and
source:=model (the ONNX models, M4.6), and the injected faults (F1). The
model tests need the exported models in data/models and skip without them.
"""

import pathlib
import time
from collections.abc import Callable, Iterator

import numpy as np
import pytest
import rclpy
import rclpy.executors
import rclpy.node
import rclpy.time
import tf2_ros
from geometry_msgs.msg import TransformStamped
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

import minifsd
from mini_fsd_perception import perception_node
from minifsd.geometry import frames
from minifsd.perception import picks

TIMEOUT = 5.0
K = frames.intrinsics_from_fovy(320, 240, 50.0)
OPTICAL = "camera_optical_frame"
# src/minifsd/__init__.py -> the repo root (an editable install).
MODELS = pathlib.Path(minifsd.__file__).resolve().parents[2] / "data/models"
MODEL_TIMEOUT = 30.0  # loading three ONNX models takes a few seconds
needs_models = pytest.mark.skipif(
    not all(
        (MODELS / name).exists()
        for name in (picks.FLOOR_MODEL, picks.FLOOR_196)
    ),
    reason="needs the exported ONNX models in data/models (M4.4, E6.5)",
)


class Camera(rclpy.node.Node):
    """Publishes what sim_node would, for a robot facing a wall 3 m ahead."""

    def __init__(self) -> None:
        super().__init__("fake_camera")
        self.clouds: list[PointCloud2] = []
        self.ages: list[float] = []  # each cloud's age on arrival, seconds
        self.overlays: list[Image] = []
        self.floors: list[Image] = []
        self.sent: list[int] = []  # each frame's stamp, nanoseconds
        self.create_subscription(
            PointCloud2, "camera/obstacles", self._on_cloud, 10
        )
        self.create_subscription(
            Image, "perception/overlay", self.overlays.append, 10
        )
        self.create_subscription(
            Image, "perception/floor", self.floors.append, 10
        )
        self.depth = self.create_publisher(Image, "camera/depth/image_raw", 10)
        self.info = self.create_publisher(
            CameraInfo, "camera/depth/camera_info", 10
        )
        self.rgb = self.create_publisher(Image, "camera/color/image_raw", 10)
        self.rgb_info = self.create_publisher(
            CameraInfo, "camera/color/camera_info", 10
        )
        t = TransformStamped()
        t.header.frame_id = "base_link"
        t.child_frame_id = OPTICAL
        t.transform.translation.z = 0.5
        q = frames.OPTICAL_TO_BASE_QUAT
        t.transform.rotation.x, t.transform.rotation.y = q.x, q.y
        t.transform.rotation.z, t.transform.rotation.w = q.z, q.w
        self._tf = tf2_ros.StaticTransformBroadcaster(self)
        self._tf.sendTransform(t)

    def _on_cloud(self, msg: PointCloud2) -> None:
        now = self.get_clock().now().nanoseconds
        stamp = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
        self.ages.append((now - stamp) * 1e-9)
        self.clouds.append(msg)

    def publish(self) -> None:
        # Stamped like a real camera, so a delayed frame's age shows.
        header = Header(frame_id=OPTICAL, stamp=self.get_clock().now().to_msg())
        self.sent.append(rclpy.time.Time.from_msg(header.stamp).nanoseconds)
        info = CameraInfo(header=header, width=K.width, height=K.height)
        info.k = K.matrix.flatten().tolist()
        self.info.publish(info)
        self.rgb_info.publish(info)
        grey = np.full((K.height, K.width, 3), 128, dtype=np.uint8)
        self.rgb.publish(
            Image(
                header=header,
                height=K.height,
                width=K.width,
                encoding="rgb8",
                step=K.width * 3,
                data=grey.tobytes(),
            )
        )
        wall = np.full((K.height, K.width), 3.0, dtype=np.float32)
        self.depth.publish(
            Image(
                header=header,
                height=K.height,
                width=K.width,
                encoding="32FC1",
                step=K.width * 4,
                data=wall.tobytes(),
            )
        )


class Harness:
    def __init__(self, source: str = "truth", **params: object) -> None:
        self.node = perception_node.PerceptionNode(
            parameter_overrides=[
                Parameter("source", value=source),
                Parameter("models_dir", value=str(MODELS)),
                *(Parameter(k, value=v) for k, v in params.items()),
            ]
        )
        self.camera = Camera()
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.camera)

    def spin_until(
        self, done: Callable[[], bool], timeout: float = TIMEOUT
    ) -> None:
        deadline = time.monotonic() + timeout
        while not done():
            assert time.monotonic() < deadline, "timed out"
            self.camera.publish()  # like a camera: keep sending frames
            for _ in range(5):
                self.executor.spin_once(timeout_sec=0.01)

    def spin_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.camera.publish()
            for _ in range(5):
                self.executor.spin_once(timeout_sec=0.01)

    def close(self) -> None:
        self.executor.shutdown()
        self.node.destroy_node()
        self.camera.destroy_node()


@pytest.fixture
def h() -> Iterator[Harness]:
    rclpy.init()
    try:
        harness = Harness()
        yield harness
        harness.close()
    finally:
        rclpy.shutdown()


def test_publishes_the_wall_in_the_robot_frame(h: Harness) -> None:
    h.spin_until(lambda: bool(h.camera.clouds))
    cloud = h.camera.clouds[-1]
    assert cloud.header.frame_id == "base_link"
    xyz = point_cloud2.read_points_numpy(cloud, field_names=("x", "y", "z"))
    assert len(xyz) > 100
    np.testing.assert_allclose(xyz[:, 0], 3.0, atol=1e-4)  # 3 m ahead
    assert xyz[:, 2].min() >= 0.05  # nothing at floor level


@needs_models
@pytest.mark.parametrize("variant", picks.VARIANTS)
def test_model_mode_turns_rgb_into_a_cloud_and_an_overlay(
    variant: str,
) -> None:
    # picked: E6's CoreML models, run in parallel (E6.6); fp32: M4.8's.
    rclpy.init()
    try:
        h = Harness(source="model", variant=variant)
        h.spin_until(
            lambda: bool(h.camera.clouds and h.camera.overlays),
            timeout=MODEL_TIMEOUT,
        )
        assert h.camera.clouds[-1].header.frame_id == "base_link"
        overlay = h.camera.overlays[-1]
        assert (overlay.width, overlay.height) == (K.width, K.height)
        assert overlay.encoding == "rgb8"
        h.close()
    finally:
        rclpy.shutdown()


def test_truth_mode_refuses_a_fault(h: Harness) -> None:
    # Blacking out an image means nothing to the sim's exact depth.
    with pytest.raises(ValueError, match="needs source model"):
        perception_node.PerceptionNode(
            parameter_overrides=[
                Parameter("source", value="truth"),
                Parameter("fault", value="blackout"),
            ]
        )


@pytest.fixture
def model() -> Iterator[Callable[..., Harness]]:
    """Makes a model-mode harness with the given fault parameters."""
    rclpy.init()
    made: list[Harness] = []

    def make(**params: object) -> Harness:
        made.append(Harness(source="model", **params))
        return made[-1]

    try:
        yield make
        for harness in made:
            harness.close()
    finally:
        rclpy.shutdown()


@needs_models
def test_a_drop_rate_of_one_loses_every_frame(
    model: Callable[..., Harness],
) -> None:
    h = model(fault="drop", fault_drop_rate=1.0)
    h.spin_for(3.0)
    assert h.camera.clouds == []
    assert h.camera.overlays == []


@needs_models
def test_a_delayed_frame_arrives_late_and_looks_old(
    model: Callable[..., Harness],
) -> None:
    h = model(fault="delay", fault_delay=1.0)
    h.spin_until(lambda: bool(h.camera.clouds), timeout=MODEL_TIMEOUT)
    # Released no sooner than its stamp plus the delay, on the same clock;
    # 1 ms for the node's float seconds.
    assert min(h.camera.ages) >= 1.0 - 1e-3


@needs_models
def test_a_blackout_turns_the_overlay_black(
    model: Callable[..., Harness],
) -> None:
    h = model(fault="blackout")
    h.spin_until(lambda: bool(h.camera.overlays), timeout=MODEL_TIMEOUT)
    overlay = h.camera.overlays[-1]
    rgb = np.frombuffer(overlay.data, np.uint8).reshape(
        overlay.height, overlay.width, 3
    )
    # The grey frame has red 128 (70 under the green floor tint, whose
    # red is 0); black has 0. Box outlines are thin, so allow 10%.
    assert np.mean(rgb[..., 0] == 0) > 0.9


@needs_models
def test_model_mode_publishes_the_floor_mask_with_the_frames_stamp(
    model: Callable[..., Harness],
) -> None:
    # The safety monitor files each mask at the robot's pose when the frame
    # was taken (S2), so the stamp must be the frame's, not the publish time.
    h = model()
    h.spin_until(lambda: bool(h.camera.floors), timeout=MODEL_TIMEOUT)
    floor = h.camera.floors[-1]
    assert floor.header.frame_id == OPTICAL
    assert rclpy.time.Time.from_msg(floor.header.stamp).nanoseconds in (
        h.camera.sent
    )
    assert (floor.width, floor.height, floor.encoding) == (
        K.width,
        K.height,
        "mono8",
    )
    mask = np.frombuffer(floor.data, np.uint8)
    assert set(np.unique(mask)) <= {0, 255}


def test_an_unknown_variant_is_refused(h: Harness) -> None:
    with pytest.raises(ValueError, match="variant must be one of"):
        perception_node.PerceptionNode(
            parameter_overrides=[
                Parameter("source", value="model"),
                Parameter("variant", value="fastest"),
            ]
        )
