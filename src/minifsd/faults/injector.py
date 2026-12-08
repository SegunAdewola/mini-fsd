"""Perception faults, switched on at a set time in a mission.

The fault runs measure which faults the safety monitor (ADR 0010) catches
and which get through. Each fault stands for something that goes wrong on
a real robot:

    blackout     the lens is covered, or the camera returns black frames
    delay        frames reach perception late (a busy bus, a slow driver)
    drop         frames are lost at a set rate
    depth_scale  depth comes out wrong by a factor (a bad scale fit)

A fault applies to frames taken at or after its start, so a mission runs
cleanly first. perception_node passes each camera frame through
Injector.arrive and processes what Injector.ready hands back; metric depth
goes through Injector.depth. Frames keep their own stamps, so a delayed
frame looks old downstream, which is what the monitor's staleness check reads.
"""

import dataclasses

import numpy as np

KINDS = ("none", "blackout", "delay", "drop", "depth_scale")


@dataclasses.dataclass(frozen=True)
class Fault:
    """One fault and its settings; the others are ignored."""

    kind: str = "none"
    start: float = 0.0  # seconds, on the frames' clock
    delay: float = 0.0  # seconds, for "delay"
    drop_rate: float = 0.0  # share of frames lost, for "drop"
    scale: float = 1.0  # depth multiplier, for "depth_scale"

    def __post_init__(self) -> None:
        """Refuses settings that can't happen.

        Raises:
            ValueError: For an unknown kind, a negative delay, a drop rate
                outside 0 to 1, or a scale that isn't positive.
        """
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.delay < 0.0:
            raise ValueError(f"delay must be >= 0, got {self.delay}")
        if not 0.0 <= self.drop_rate <= 1.0:
            raise ValueError(
                f"drop_rate must be in [0, 1], got {self.drop_rate}"
            )
        if self.scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {self.scale}")


class Injector:
    """Applies one fault to a stream of camera frames and depth maps."""

    def __init__(self, fault: Fault, seed: int = 0) -> None:
        """Starts with no frames held.

        Args:
            fault: The fault to apply.
            seed: For the drop fault's random draws, so a run repeats.
        """
        self.fault = fault
        self._rng = np.random.default_rng(seed)
        # (when it may leave, its stamp, the frame), in arrival order.
        self._held: list[tuple[float, float, np.ndarray]] = []

    def _on(self, stamp: float, kind: str) -> bool:
        return self.fault.kind == kind and stamp >= self.fault.start

    def arrive(self, stamp: float, rgb: np.ndarray) -> None:
        """Takes in one camera frame, taken at `stamp` seconds."""
        if (
            self._on(stamp, "drop")
            and self._rng.random() < self.fault.drop_rate
        ):
            return
        if self._on(stamp, "blackout"):
            rgb = np.zeros_like(rgb)
        release = stamp + (
            self.fault.delay if self._on(stamp, "delay") else 0.0
        )
        self._held.append((release, stamp, rgb))

    def ready(self, now: float) -> list[tuple[float, np.ndarray]]:
        """The frames due by `now`, oldest first, with their own stamps."""
        due = [(s, rgb) for release, s, rgb in self._held if release <= now]
        self._held = [h for h in self._held if h[0] > now]
        return due

    def depth(self, stamp: float, depth: np.ndarray) -> np.ndarray:
        """Metric depth for the frame taken at `stamp`, scaled if faulty."""
        if self._on(stamp, "depth_scale"):
            scaled: np.ndarray = depth * self.fault.scale
            return scaled
        return depth
