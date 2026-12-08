"""ROS 2 node: the camera to an obstacle point cloud for Nav2.

The logic lives in minifsd (ADR 0003); this node converts messages. Two
sources, chosen by the `source` parameter:

- truth: camera/depth/image_raw, the sim's exact depth in metres,
  straight into obstacle points (minifsd.perception.obstacles).
- model: camera/color/image_raw through the picked models in ONNX
  Runtime (minifsd.perception.pipeline): floor mask, boxes and depth scaled
  on the floor each frame. variant:=picked (the default) runs the models
  picked for the edge budget through CoreML, with the floor model at 196 px
  and the three running at the same time; variant:=fp32 runs them FP32 on
  the CPU, one after another
  (minifsd.perception.picks). It also publishes perception/overlay, the RGB
  frame with the floor tinted and the boxes drawn, for RViz, and
  perception/floor, the floor mask (mono8, 255 on the floor) with the
  frame's own stamp, for the safety monitor.

Either way the cloud goes to camera/obstacles in base_link, which the
costmaps' obstacle layers mark. The camera's pose comes from TF and its
intrinsics from CameraInfo, so nothing here assumes the sim.

Model mode keeps only the newest frame (queue depth 1): a model slower than
the camera should skip frames, not fall behind on old ones.

Model mode can also inject one fault from a set time
(minifsd.faults.injector): fault:=blackout, delay, drop or depth_scale, with
fault_start, fault_delay, fault_drop_rate, fault_scale and fault_seed. Every
frame goes through the injector; a delayed one is released by a 10 ms timer
and keeps its own stamp, so it reaches the costmaps and the safety monitor
looking old. Truth mode refuses faults: blacking out an image means nothing
to the sim's exact depth, and the fault runs test the robot on the models.
"""

import math
import pathlib

import numpy as np
import rclpy
import rclpy.executors
import rclpy.node
import rclpy.time
import tf2_ros
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from minifsd.demo import overlay
from minifsd.faults import injector
from minifsd.geometry import frames
from minifsd.perception import obstacles, picks, pipeline

SOURCES = ("truth", "model")
DELAY_TICK = 0.01  # seconds between checks for delayed frames


class PerceptionNode(rclpy.node.Node):
    """Publishes the obstacle points the camera sees."""

    def __init__(self, **kwargs: object) -> None:
        """Sets up the source's subscriptions, the publishers and TF.

        Args:
            **kwargs: Passed to rclpy's Node (tests set parameters this way).

        Raises:
            ValueError: For an unknown source or a bad fault, or any fault
                with source truth.
        """
        super().__init__("perception", **kwargs)  # type: ignore[arg-type]
        self._target = self.declare_parameter("target_frame", "base_link").value
        source = self.declare_parameter("source", "truth").value
        models = pathlib.Path(
            self.declare_parameter("models_dir", "data/models").value
        )
        threads = self.declare_parameter("threads", 2).value
        variant_name = self.declare_parameter("variant", "picked").value
        fault = injector.Fault(
            kind=self.declare_parameter("fault", "none").value,
            start=self.declare_parameter("fault_start", 0.0).value,
            delay=self.declare_parameter("fault_delay", 0.0).value,
            drop_rate=self.declare_parameter("fault_drop_rate", 0.0).value,
            scale=self.declare_parameter("fault_scale", 1.0).value,
        )
        seed = self.declare_parameter("fault_seed", 0).value
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        if source == "truth" and fault.kind != "none":
            raise ValueError(
                f"fault {fault.kind!r} needs source model, not truth"
            )
        self._intrinsics: frames.Intrinsics | None = None
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self._cloud = self.create_publisher(PointCloud2, "camera/obstacles", 10)
        if source == "truth":
            self.create_subscription(
                CameraInfo, "camera/depth/camera_info", self._on_info, 10
            )
            self.create_subscription(
                Image, "camera/depth/image_raw", self._on_depth, 10
            )
            return
        self._pipeline = picks.build(models, variant_name, threads)
        self._frames = 0
        self._from_floor = 0
        self._injector = injector.Injector(fault, seed)
        # The held frames' headers, by stamp, to publish with each.
        self._headers: dict[float, Header] = {}
        if fault.kind == "delay":
            self.create_timer(DELAY_TICK, self._release_due)
        self._overlay = self.create_publisher(Image, "perception/overlay", 1)
        self._floor = self.create_publisher(Image, "perception/floor", 1)
        self.create_subscription(
            CameraInfo, "camera/color/camera_info", self._on_info, 10
        )
        self.create_subscription(
            Image, "camera/color/image_raw", self._on_rgb, 1
        )
        self.get_logger().info(
            f"running the {variant_name} models from {models}"
        )
        if fault.kind != "none":
            self.get_logger().warn(f"injecting {fault}")

    def _on_info(self, msg: CameraInfo) -> None:
        # K is row-major: [fx 0 cx; 0 fy cy; 0 0 1].
        k = msg.k
        self._intrinsics = frames.Intrinsics(
            width=msg.width,
            height=msg.height,
            fx=k[0],
            fy=k[4],
            cx=k[2],
            cy=k[5],
        )

    def _camera_pose(
        self, frame_id: str
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """(rotation, translation) of the optical frame in base_link."""
        try:
            # The camera is fixed on the robot, so the latest transform
            # (time 0) is right for every image.
            t = self._tf_buffer.lookup_transform(
                self._target, frame_id, rclpy.time.Time()
            ).transform
        except tf2_ros.TransformException as error:
            self.get_logger().warn(
                f"no transform yet: {error}", throttle_duration_sec=2.0
            )
            return None
        rotation = frames.quaternion_to_matrix(
            frames.Quaternion(
                t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w
            )
        )
        translation = np.array(
            [t.translation.x, t.translation.y, t.translation.z]
        )
        return rotation, translation

    def _publish_cloud(self, stamp: object, points: np.ndarray) -> None:
        header = Header(stamp=stamp, frame_id=self._target)
        self._cloud.publish(point_cloud2.create_cloud_xyz32(header, points))

    def _on_depth(self, msg: Image) -> None:
        if self._intrinsics is None:
            return  # no camera_info yet
        if msg.encoding != "32FC1":
            self.get_logger().error(
                f"expected 32FC1 depth, got {msg.encoding}", once=True
            )
            return
        pose = self._camera_pose(msg.header.frame_id)
        if pose is None:
            return
        # Rows may be padded: step is bytes per row, 4 bytes per float.
        depth = np.frombuffer(msg.data, dtype=np.float32).reshape(
            msg.height, msg.step // 4
        )[:, : msg.width]
        points = obstacles.obstacle_points(depth, self._intrinsics, *pose)
        self._publish_cloud(msg.header.stamp, points)

    def _on_rgb(self, msg: Image) -> None:
        if self._intrinsics is None:
            return  # no camera_info yet
        if msg.encoding != "rgb8":
            self.get_logger().error(
                f"expected rgb8, got {msg.encoding}", once=True
            )
            return
        # Rows may be padded: step is bytes per row, 3 bytes per pixel.
        rgb = (
            np.frombuffer(msg.data, dtype=np.uint8)
            .reshape(msg.height, msg.step)[:, : msg.width * 3]
            .reshape(msg.height, msg.width, 3)
        )
        stamp = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        self._headers[stamp] = msg.header
        self._injector.arrive(stamp, rgb)
        if self._injector.fault.kind != "delay":
            self._release(math.inf)  # nothing is held back: run it now

    def _release_due(self) -> None:
        self._release(self.get_clock().now().nanoseconds * 1e-9)

    def _release(self, now: float) -> None:
        """Runs the newest frame the injector has released by `now`.

        Older released frames are skipped, as the queue depth of 1 skips
        frames the models are too slow for.
        """
        due = self._injector.ready(now)
        if not due:
            return
        stamp, rgb = due[-1]
        header = self._headers[stamp]
        # Forget the headers of this frame and every frame before it,
        # dropped or skipped.
        self._headers = {s: h for s, h in self._headers.items() if s > stamp}
        self._process(header, rgb)

    def _process(self, header: Header, rgb: np.ndarray) -> None:
        if self._intrinsics is None:
            return
        pose = self._camera_pose(header.frame_id)
        if pose is None:
            return
        stamp = rclpy.time.Time.from_msg(header.stamp).nanoseconds * 1e-9
        seen = self._pipeline(
            rgb,
            self._intrinsics,
            *pose,
            adjust=lambda depth: self._injector.depth(stamp, depth),
        )
        self._publish_cloud(header.stamp, seen.points)
        height, width = rgb.shape[:2]
        mask = np.where(seen.floor, 255, 0).astype(np.uint8)
        self._floor.publish(
            Image(
                header=header,  # the frame's stamp: when the view was true
                height=height,
                width=width,
                encoding="mono8",
                step=width,
                data=mask.tobytes(),
            )
        )
        drawn = overlay.draw_boxes(
            overlay.draw_floor(rgb, seen.floor), pipeline.confident(seen.boxes)
        )
        self._overlay.publish(
            Image(
                header=header,
                height=height,
                width=width,
                encoding="rgb8",
                step=width * 3,
                data=drawn.tobytes(),
            )
        )
        # How often the floor, not the fallback, set the depth scale.
        self._frames += 1
        self._from_floor += int(seen.metric.from_floor)
        self.get_logger().info(
            f"{self._frames} frames, scale from the floor in "
            f"{100 * self._from_floor / self._frames:.0f}%",
            throttle_duration_sec=10.0,
        )


def main() -> None:
    """Entry point for `ros2 run mini_fsd_perception perception_node`."""
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        # Ctrl-C, or `ros2 launch` stopping its nodes: the normal ways out.
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
