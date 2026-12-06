"""ROS 2 node: forward motion only onto floor seen (S2, ADR 0010).

The logic lives in minifsd.safety.monitor (ADR 0003); this node converts
messages. It sits between Nav2 and the sim: Nav2 publishes cmd_vel_nav, and
the monitor passes each command on to cmd_vel, with its forward speed set to
0 if the stopping path ahead isn't remembered floor or the newest floor mask
is stale. Turning always passes.

Each mask on perception/floor carries its camera frame's stamp, and is filed
into the floor memory at the robot's pose at that stamp, since the robot has
moved on by the time the mask arrives. The poses come from odom, kept for a
second (minifsd.safety.monitor.PoseHistory), not from TF: odom arrives on
this node's own executor, in order, while TF's listener thread fell 100 to
270 ms behind under load (S2). Each command is checked at the newest pose.
TF gives only the camera's mount on the robot, which is static.

Stops are counted by minifsd.safety.monitor.Gate, logged with their reason
and published on safety/stops after every command, for S3's table.
"""

import math

import numpy as np
import rclpy
import rclpy.executors
import rclpy.node
import rclpy.time
import tf2_ros
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import UInt32

from minifsd.geometry import frames
from minifsd.safety import monitor

# The stopping distance's latency: E6.6's p95 for the picked stack, until
# E6.4 gives the loaded p95 (S1, decided 2026-12-05).
LATENCY = 0.060


class SafetyMonitor(rclpy.node.Node):
    """Lets Nav2's commands through when the path ahead is known floor."""

    def __init__(self, **kwargs: object) -> None:
        """Declares parameters and wires the topics."""
        super().__init__("safety_monitor", **kwargs)
        self._latency = self.declare_parameter("latency", LATENCY).value
        max_age = self.declare_parameter("max_age", monitor.MAX_AGE).value
        self._base = self.declare_parameter("base_frame", "base_link").value
        self._gate = monitor.Gate(max_age)
        self._memory: monitor.FloorMemory | None = None
        self._intrinsics: frames.Intrinsics | None = None
        self._newest = -math.inf  # stamp of the newest mask filed, seconds
        self._poses = monitor.PoseHistory()
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self._cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self._stops = self.create_publisher(UInt32, "safety/stops", 10)
        self.create_subscription(
            CameraInfo, "camera/color/camera_info", self._on_info, 10
        )
        self.create_subscription(Odometry, "odom", self._on_odom, 50)
        self.create_subscription(Image, "perception/floor", self._on_mask, 1)
        self.create_subscription(Twist, "cmd_vel_nav", self._on_command, 10)

    def _on_info(self, msg: CameraInfo) -> None:
        k = msg.k  # row-major: [fx 0 cx; 0 fy cy; 0 0 1]
        self._intrinsics = frames.Intrinsics(
            width=msg.width,
            height=msg.height,
            fx=k[0],
            fy=k[4],
            cx=k[2],
            cy=k[5],
        )

    def _camera(self, frame_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(rotation, translation) of the camera frame in base_link, or None.

        The camera is fixed on the robot, so the latest transform is right
        for every mask.
        """
        try:
            t = self._tf_buffer.lookup_transform(
                self._base, frame_id, rclpy.time.Time()
            )
        except tf2_ros.TransformException:
            return None
        r, p = t.transform.rotation, t.transform.translation
        rotation = frames.quaternion_to_matrix(
            frames.Quaternion(r.x, r.y, r.z, r.w)
        )
        return rotation, np.array([p.x, p.y, p.z])

    def _on_odom(self, msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        rotation = frames.quaternion_to_matrix(
            frames.Quaternion(q.x, q.y, q.z, q.w)
        )
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        stamp = rclpy.time.Time.from_msg(msg.header.stamp)
        self._poses.add(stamp.nanoseconds * 1e-9, monitor.Pose(p.x, p.y, yaw))

    def _on_mask(self, msg: Image) -> None:
        if self._intrinsics is None:
            return  # no camera_info yet
        if msg.encoding != "mono8":
            self.get_logger().error(
                f"expected a mono8 mask, got {msg.encoding}", once=True
            )
            return
        stamp = rclpy.time.Time.from_msg(msg.header.stamp)
        pose = self._poses.at(stamp.nanoseconds * 1e-9)
        camera = self._camera(msg.header.frame_id)
        if pose is None or camera is None:
            self.get_logger().warn(
                "no pose for a floor mask; dropped", throttle_duration_sec=2.0
            )
            return
        if self._memory is None:
            self._memory = monitor.FloorMemory(pose)
        # Rows may be padded: step is bytes per row.
        mask = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            msg.height, msg.step
        )[:, : msg.width]
        self._memory.see(mask > 127, self._intrinsics, *camera, pose)
        self._newest = max(self._newest, stamp.nanoseconds * 1e-9)

    def _on_command(self, msg: Twist) -> None:
        now = self.get_clock().now()
        pose = self._poses.at(math.inf)  # the newest
        v, w = msg.linear.x, msg.angular.z
        clear = False
        if pose is not None and self._memory is not None:
            distance = monitor.stopping_distance(v, self._latency)
            clear = self._memory.path_clear(pose, distance)
        age = now.nanoseconds * 1e-9 - self._newest
        before = self._gate.stops
        decision = self._gate.check(v, w, clear, age)
        if self._gate.stops > before:
            self.get_logger().warn(
                f"stop {self._gate.stops}: "
                + (
                    f"no floor mask for {age:.2f} s"
                    if decision.reason == "stale"
                    else "path ahead not seen as floor"
                )
            )
        out = Twist()
        out.linear.x, out.angular.z = decision.v, decision.w
        self._cmd.publish(out)
        self._stops.publish(UInt32(data=self._gate.stops))


def main() -> None:
    """Entry point for `ros2 run mini_fsd_safety safety_monitor`."""
    rclpy.init()
    node = SafetyMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        # Ctrl-C, or `ros2 launch` stopping its nodes: the normal ways out.
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
