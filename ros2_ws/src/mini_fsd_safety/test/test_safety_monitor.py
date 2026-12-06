"""Smoke tests for safety_monitor against a fake robot (S2).

The fake stands in for the sim and perception_node: it publishes the robot's
pose on odom, broadcasts the camera's mount on TF, and publishes CameraInfo
and floor masks stamped like camera frames. Nav2 is a publisher on cmd_vel_nav.
The floor memory's rules are tested in minifsd (tests/safety); these check
only the wiring: masks in, commands through or stopped, stops counted.

The robot spawns at x = 0 facing +x, and the 1.2 m around the spawn starts
as floor, so the robot can leave it (ADR 0010). A view with no floor can
only block the robot once it is past that circle, at x = 1.5.
"""

import time
from collections.abc import Callable, Iterator

import pytest
import rclpy
import rclpy.executors
import rclpy.node
import rclpy.time
import tf2_ros
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header, UInt32

from mini_fsd_safety import safety_monitor
from minifsd.geometry import frames

TIMEOUT = 5.0
K = frames.intrinsics_from_fovy(320, 240, 50.0)
OPTICAL = "camera_optical_frame"
FORWARD = 0.3  # m/s, within MPPI's 0.5
TURN = 0.4  # rad/s
SPINS_PER_TICK = 20  # well over the 6 callbacks a tick makes
# colcon tests the packages in parallel. These tests publish odom and read
# cmd_vel, as sim_node's do, so on the shared default domain each read the
# other's messages. A domain of their own keeps them apart.
DOMAIN = 42


class FakeRobot(rclpy.node.Node):
    """The robot's pose, its camera and Nav2's commands, all set by hand."""

    def __init__(self) -> None:
        super().__init__("fake_robot")
        self.x = 0.0
        self.floor: bool | None = True  # None: perception has gone quiet
        self._last_stamp: Time | None = None
        self.out: list[Twist] = []
        self.stops: list[int] = []
        self.create_subscription(Twist, "cmd_vel", self.out.append, 10)
        self.create_subscription(
            UInt32, "safety/stops", lambda m: self.stops.append(m.data), 10
        )
        self.nav = self.create_publisher(Twist, "cmd_vel_nav", 10)
        self.mask = self.create_publisher(Image, "perception/floor", 10)
        self.info = self.create_publisher(
            CameraInfo, "camera/color/camera_info", 10
        )
        self.odom = self.create_publisher(Odometry, "odom", 50)
        mount = TransformStamped()
        mount.header.frame_id = "base_link"
        mount.child_frame_id = OPTICAL
        mount.transform.translation.z = 0.5
        q = frames.OPTICAL_TO_BASE_QUAT
        mount.transform.rotation.x, mount.transform.rotation.y = q.x, q.y
        mount.transform.rotation.z, mount.transform.rotation.w = q.z, q.w
        self._static = tf2_ros.StaticTransformBroadcaster(self)
        self._static.sendTransform(mount)

    def tick(self) -> None:
        """The pose now, the mask of the previous tick's frame, a command.

        Like perception_node, whose mask comes out a model run (about 50 ms)
        after its frame.
        """
        stamp = self.get_clock().now().to_msg()
        frame_stamp = self._last_stamp or stamp
        self._last_stamp = stamp
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = self.x
        odom.pose.pose.orientation.w = 1.0
        self.odom.publish(odom)
        header = Header(frame_id=OPTICAL, stamp=frame_stamp)
        info = CameraInfo(header=header, width=K.width, height=K.height)
        info.k = K.matrix.flatten().tolist()
        self.info.publish(info)
        if self.floor is not None:
            value = 255 if self.floor else 0
            self.mask.publish(
                Image(
                    header=header,
                    height=K.height,
                    width=K.width,
                    encoding="mono8",
                    step=K.width,
                    data=bytes([value]) * (K.width * K.height),
                )
            )
        command = Twist()
        command.linear.x, command.angular.z = FORWARD, TURN
        self.nav.publish(command)


class Harness:
    def __init__(self) -> None:
        self.node = safety_monitor.SafetyMonitor()
        self.robot = FakeRobot()
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.robot)

    def spin_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.robot.tick()
            # A tick makes 6 callbacks (odom, info, mask and command in the
            # monitor; cmd_vel and stops here). Spinning fewer let odom's
            # queue fall behind under load, so commands met old poses.
            for _ in range(SPINS_PER_TICK):
                self.executor.spin_once(timeout_sec=0.005)

    def spin_until(self, done: Callable[[], bool]) -> None:
        deadline = time.monotonic() + TIMEOUT
        while not done():
            assert time.monotonic() < deadline, "timed out"
            self.spin_for(0.05)

    def latest(self) -> Twist:
        """The newest command out, after a fresh one arrives."""
        count = len(self.robot.out)
        self.spin_until(lambda: len(self.robot.out) > count)
        return self.robot.out[-1]

    def close(self) -> None:
        self.executor.shutdown()
        self.node.destroy_node()
        self.robot.destroy_node()


@pytest.fixture
def h() -> Iterator[Harness]:
    rclpy.init(domain_id=DOMAIN)
    try:
        harness = Harness()
        harness.spin_for(0.5)  # TF and the first masks settle
        yield harness
        harness.close()
    finally:
        rclpy.shutdown()


def _view_then_drive(h: Harness, floor: bool) -> None:
    """Sees the strip 1.07 to 2.5 m ahead from the spawn, then drives in.

    The camera can't see the floor nearer than 1.07 m, so the path ahead of
    the robot at x = 1.5 is what it saw from x = 0.
    """
    h.robot.x, h.robot.floor = 0.0, floor
    h.spin_for(0.5)
    h.robot.x = 1.5
    h.spin_for(0.3)


def test_forward_motion_onto_floor_seen_passes(h: Harness) -> None:
    _view_then_drive(h, floor=True)
    out = h.latest()
    assert (out.linear.x, out.angular.z) == pytest.approx((FORWARD, TURN))
    assert h.robot.stops[-1] == 0


def test_forward_motion_onto_no_floor_stops_but_turning_passes(
    h: Harness,
) -> None:
    _view_then_drive(h, floor=False)
    out = h.latest()
    assert (out.linear.x, out.angular.z) == pytest.approx((0.0, TURN))
    assert h.robot.stops[-1] == 1  # one blocked stretch, however long


def test_no_mask_for_too_long_stops_forward_motion(h: Harness) -> None:
    h.robot.floor = None
    h.spin_for(safety_monitor.monitor.MAX_AGE + 0.3)
    out = h.latest()
    assert (out.linear.x, out.angular.z) == pytest.approx((0.0, TURN))
    assert h.robot.stops[-1] == 1


def test_each_blocked_stretch_is_one_stop(h: Harness) -> None:
    _view_then_drive(h, floor=False)
    _view_then_drive(h, floor=True)  # the walker has gone; seen again
    _view_then_drive(h, floor=False)
    h.latest()
    assert h.robot.stops[-1] == 2
