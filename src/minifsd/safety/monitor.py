"""Drive only onto floor that has been seen (ADR 0010).

The robot's camera is level, 0.5 m up, with a 50 degree vertical view, so it
first sees the floor 1.07 m ahead. The robot stops within about 0.4 m, all of
it out of view, so the monitor keeps a memory of the floor: a sparse grid of
5 cm cells in the odometry frame, each holding its last sighting, floor or
not floor (a cell never seen holds nothing). Each frame, the floor mask's pixels
are put on the floor (ground.floor_points) and moved into odom with the
robot's pose. A cell any non-floor pixel lands in is not floor: an obstacle's
pixels land on the floor behind its base, which the obstacle hides anyway.
The newest sighting wins, so a cell a walker covered reads as floor again
once the walker has gone.

Forward motion is allowed only when every cell of the stopping path last
read as floor. Sightings don't expire, since a timeout would catch nothing in
the blind strip; cells farther than RANGE from the robot are forgotten, since
odometry drifts. At start the cells within SPAWN_CLEAR are floor, or the
robot could never move; the first frame overwrites the part it can see.

Turning in place and reversing always pass (there is no rear camera), and a
frame older than MAX_AGE stops forward motion.
"""

import bisect
import dataclasses
import math

import numpy as np

from minifsd.geometry import frames, ground
from minifsd.world import mjcf

CELL = 0.05  # metres
# Memory reach. Past about 2.5 m a pixel row covers 5 cm of floor or more,
# so the mask says little there anyway.
RANGE = 2.5
# The camera's blind 1.07 m plus a margin. Clutter keeps 1 m clear around
# the spawn; the ring between 1 m and here is in view whenever the robot
# faces it, and the first frame overwrites it.
SPAWN_CLEAR = 1.2
DECEL = 3.0  # m/s^2, MPPI's ax_min (nav2.yaml)
MARGIN = 0.1  # metres, on top of the stopping distance
MAX_AGE = 0.5  # seconds before a frame counts as stale
# Seconds from a frame to its mask, for the stopping distance: the measured
# p95 for the chosen perception stack under load (sim, Nav2 and RViz
# running).
LATENCY = 0.118
STRIDE = 2  # every second pixel, each way: 19200 points a frame at 320 x 240
ROBOT_RADIUS = mjcf.ROBOT_RADIUS


@dataclasses.dataclass(frozen=True)
class Pose:
    """base_link in odom: position in metres, heading in radians."""

    x: float
    y: float
    yaw: float

    def to_odom(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) base_link x, y to odom x, y."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rotation = np.array([[c, -s], [s, c]])
        moved: np.ndarray = points @ rotation.T + [self.x, self.y]
        return moved


class PoseHistory:
    """The robot's recent poses, to file each mask where it was taken.

    A mask arrives a model run after its frame, by when the robot has moved
    on; the node looks up the pose at the frame's stamp here.
    """

    def __init__(self, keep: float = 1.0) -> None:
        """Starts empty.

        Args:
            keep: Seconds of poses to keep, counted back from the newest.
        """
        self.keep = keep
        self._times: list[float] = []
        self._poses: list[Pose] = []

    def add(self, t: float, pose: Pose) -> None:
        """Records the pose at time t (seconds), in time order."""
        self._times.append(t)
        self._poses.append(pose)
        old = bisect.bisect_left(self._times, t - self.keep)
        del self._times[:old], self._poses[:old]

    def at(self, t: float) -> Pose | None:
        """The newest pose at or before t, or None if t is before them all.

        A t past the newest pose gets the newest: the robot can't have gone
        far in the moment since.
        """
        i = bisect.bisect_right(self._times, t)
        return self._poses[i - 1] if i else None


def stopping_distance(
    v: float, latency: float, decel: float = DECEL, margin: float = MARGIN
) -> float:
    """How far ahead the path must be clear at forward speed v.

    Perception's latency (the frame being acted on is that old), then
    braking at decel, then a margin. 0 when not moving forward.
    """
    if v <= 0.0:
        return 0.0
    return v * latency + v * v / (2.0 * decel) + margin


class FloorMemory:
    """Each grid cell's last sighting: floor (True) or not floor (False)."""

    def __init__(
        self,
        start: Pose,
        cell: float = CELL,
        clear_radius: float = SPAWN_CLEAR,
        reach: float = RANGE,
    ) -> None:
        """Starts with the cells around the start pose marked floor.

        Args:
            start: The robot's pose when the monitor starts.
            cell: Cell side, metres.
            clear_radius: Cells whose centres are this close to the start
                are floor; 0 for none.
            reach: Cells farther than this from the robot are forgotten.
        """
        self.cell = cell
        self.reach = reach
        self._seen: dict[tuple[int, int], bool] = {}
        # Step through cell indices, not coordinates: 7 * 0.05 / 0.05 is
        # 6.999..., so stepping in metres skips and repeats cells.
        n = math.ceil(clear_radius / cell) + 1
        ci, cj = self._key(start.x, start.y)
        for i in range(ci - n, ci + n + 1):
            for j in range(cj - n, cj + n + 1):
                if self._distance((i, j), start) <= clear_radius:
                    self._seen[(i, j)] = True

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return math.floor(x / self.cell), math.floor(y / self.cell)

    def _distance(self, key: tuple[int, int], pose: Pose) -> float:
        cx, cy = (key[0] + 0.5) * self.cell, (key[1] + 0.5) * self.cell
        return math.hypot(cx - pose.x, cy - pose.y)

    def see(
        self,
        floor: np.ndarray,
        k: frames.Intrinsics,
        rotation: np.ndarray,
        translation: np.ndarray,
        pose: Pose,
        stride: int = STRIDE,
    ) -> None:
        """Records one frame's floor mask.

        Args:
            floor: (H, W) bool, the floor model's mask.
            k: The camera's intrinsics.
            rotation: (3, 3) optical frame to base_link (from TF).
            translation: (3,) the camera in base_link.
            pose: The robot's pose when the frame was taken.
            stride: Use every stride-th pixel each way.
        """
        v, u = np.mgrid[0 : k.height : stride, 0 : k.width : stride]
        pixels = np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float64)
        labels = floor[v.ravel(), u.ravel()]
        points = ground.floor_points(pixels, k, rotation, translation)
        on_floor = np.isfinite(points[:, 0])  # above the horizon: no floor
        xy = pose.to_odom(points[on_floor, :2])
        labels = labels[on_floor]
        near = np.hypot(xy[:, 0] - pose.x, xy[:, 1] - pose.y) <= self.reach
        xy, labels = xy[near], labels[near]
        cells = np.floor(xy / self.cell).astype(np.int64)
        # One label per cell: floor only if every pixel in it is floor.
        keys, inverse = np.unique(cells, axis=0, return_inverse=True)
        all_floor = np.ones(len(keys), bool)
        np.logical_and.at(all_floor, inverse.ravel(), labels)
        for (i, j), label in zip(
            keys.tolist(), all_floor.tolist(), strict=True
        ):
            self._seen[(i, j)] = label
        self._forget(pose)

    def _forget(self, pose: Pose) -> None:
        far = [
            key for key in self._seen if self._distance(key, pose) > self.reach
        ]
        for key in far:
            del self._seen[key]

    def path_clear(
        self, pose: Pose, distance: float, width: float = 2 * ROBOT_RADIUS
    ) -> bool:
        """True if every cell of the path ahead last read as floor.

        Args:
            pose: The robot's pose now.
            distance: How far past the robot's front edge the path runs.
            width: The path's width, the robot's.
        """
        if distance <= 0.0:
            return True
        step = self.cell / 2  # half a cell, so no cell is stepped over
        xs = np.linspace(
            ROBOT_RADIUS,
            ROBOT_RADIUS + distance,
            max(2, math.ceil(distance / step) + 1),
        )
        ys = np.linspace(
            -width / 2, width / 2, max(2, math.ceil(width / step) + 1)
        )
        gx, gy = np.meshgrid(xs, ys)
        xy = pose.to_odom(np.stack([gx.ravel(), gy.ravel()], axis=1))
        cells = {
            tuple(c) for c in np.floor(xy / self.cell).astype(np.int64).tolist()
        }
        return all(self._seen.get((i, j), False) for i, j in cells)


def limit(
    v: float, w: float, clear: bool, frame_age: float, max_age: float = MAX_AGE
) -> tuple[float, float]:
    """The command the monitor lets through.

    Args:
        v: Forward speed asked for, m/s.
        w: Turn rate asked for, rad/s; always passed.
        clear: Whether the stopping path is remembered floor.
        frame_age: Seconds since the newest floor mask was taken.
        max_age: Older than this, perception counts as stale.

    Returns:
        (v, w), with v set to 0 if moving forward isn't safe.
    """
    if v > 0.0 and (not clear or frame_age > max_age):
        return 0.0, w
    return v, w


@dataclasses.dataclass(frozen=True)
class Decision:
    """What the monitor did with one command.

    Attributes:
        v: Forward speed let through, m/s.
        w: Turn rate let through, rad/s.
        reason: None if the command passed as asked; "stale" if the newest
            frame is too old, else "path" if the stopping path isn't
            remembered floor.
    """

    v: float
    w: float
    reason: str | None


class Gate:
    """limit() with a count of stops, for the node and the closed-loop results.

    A stop is the start of a blocked stretch: forward motion refused after
    it was last allowed (or at the start). The stretch lasts until a forward
    command passes, so the turns Nav2 tries while blocked don't count again;
    one long wait is one stop, as one long scrape is one bump
    (closed_loop.Bumps).
    """

    def __init__(self, max_age: float = MAX_AGE) -> None:
        """Starts with no stops.

        Args:
            max_age: Seconds before a frame counts as stale.
        """
        self.max_age = max_age
        self.stops = 0
        self._blocked = False

    def check(
        self, v: float, w: float, clear: bool, frame_age: float
    ) -> Decision:
        """Limits one command and counts it if it starts a stop.

        Args:
            v: Forward speed asked for, m/s.
            w: Turn rate asked for, rad/s.
            clear: Whether the stopping path is remembered floor.
            frame_age: Seconds since the newest floor mask was taken.
        """
        out_v, out_w = limit(v, w, clear, frame_age, self.max_age)
        if v <= 0.0:
            return Decision(out_v, out_w, None)
        reason = None
        if frame_age > self.max_age:
            reason = "stale"
        elif not clear:
            reason = "path"
        blocked = reason is not None
        if blocked and not self._blocked:
            self.stops += 1
        self._blocked = blocked
        return Decision(out_v, out_w, reason)
