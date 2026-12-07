"""Strip-crossing geometry in the env frame: x forward, runway surface at z = 0, pit from x = 0 to `pit_length`.

approach runway | pit (dug in, or a ground standing on the runways), side walls beyond pit_width | exit runway

The floor of a dug pit lies `pit_depth` below the runways; a ground fills it up to them. Over `ramp_length` at
each end and `side_ramp_length` at each side the floor slopes between the runway level and the pit floor.
Upstream: robotic_world_model `eval_newton/src/eval_newton/strip/layout.py` (newton-eval, #23).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from oamt.grounds.patch import Patch

Vec3 = tuple[float, float, float]
Axis = Literal["x", "y"]


def _rotation_matrix(axis: Axis | None, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.eye(3)


# (pit depth, end ramp length) [m] per ground
PITS: dict[str, tuple[float, float]] = {
    "gravel": (0.05, 0.0),  # a stone deep
    "foam": (0.10, 0.0),
    "memory_foam": (0.10, 0.0),
    "ice": (0.10, 0.0),
    "water": (0.20, 0.6),
    "snow": (0.25, 0.0),
    "mud": (0.15, 0.0),
}
# the strip around a material's pit
MATERIAL_STRIP: dict[str, float | bool] = {
    "pit_length": 2.0,
    "pit_width": 2.0,
    "side_ramp_length": 0.0,
    "spawn_gap": 1.5,
    "finish_margin": 0.5,
    "max_time": 30.0,
    "elevated": False,
}
# the long strip: room for a steady state after the entry (`oamt.strip.metrics`)
LONG_STRIP = MATERIAL_STRIP | {"pit_length": 8.0, "max_time": 40.0}


@dataclass(frozen=True)
class Box:
    """A box of `size` centred at `center`, turned by `angle` about its centre around `axis` (box -> env frame)."""

    name: str
    size: Vec3
    center: Vec3
    axis: Axis | None = None
    angle: float = 0.0

    @classmethod
    def from_corners(cls, name: str, lower: Vec3, upper: Vec3) -> Box:
        size = (upper[0] - lower[0], upper[1] - lower[1], upper[2] - lower[2])
        center = ((lower[0] + upper[0]) / 2, (lower[1] + upper[1]) / 2, (lower[2] + upper[2]) / 2)
        return cls(name, size, center)

    @property
    def quat_xyzw(self) -> tuple[float, float, float, float]:
        half = self.angle / 2
        if self.axis is None:
            return (0.0, 0.0, 0.0, 1.0)
        x, y = (math.sin(half), 0.0) if self.axis == "x" else (0.0, math.sin(half))
        return (x, y, 0.0, math.cos(half))

    def top_corners(self) -> np.ndarray:
        """Corners (4, 3) of the top face in the env frame."""
        hx, hy, hz = (s / 2 for s in self.size)
        local = np.array([[sx * hx, sy * hy, hz] for sx in (-1, 1) for sy in (-1, 1)])
        return np.asarray(self.center) + local @ _rotation_matrix(self.axis, self.angle).T


@dataclass(frozen=True)
class StripLayout:
    """Dimensions [m]."""

    pit_length: float = 2.0
    pit_width: float = 1.2
    pit_depth: float = 0.10
    ramp_length: float = 0.3  # along x at the entry and exit; 0 is a vertical step
    side_ramp_length: float = 0.0  # along y at each side wall; 0 is a vertical step
    approach_length: float = 2.5
    exit_length: float = 1.5
    spawn_gap: float = 1.5  # spawn point (base) to the start of the pit
    finish_margin: float = 0.5  # crossed once the base is this far past the end of the pit
    wall_width: float = 0.4
    base_thickness: float = 0.10
    # the pit's ground stands on the runways (ramps unused) instead of filling a dug pit
    elevated: bool = False

    def __post_init__(self) -> None:
        for name in (
            "pit_length",
            "pit_width",
            "pit_depth",
            "approach_length",
            "exit_length",
            "base_thickness",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= 2.0 * self.ramp_length < self.pit_length:
            raise ValueError(
                "the end ramps must fit in the pit length with a flat floor between them"
            )
        if not 0.0 <= 2.0 * self.side_ramp_length < self.pit_width:
            raise ValueError(
                "the side ramps must fit in the pit width with a flat floor between them"
            )

    @property
    def spawn_x(self) -> float:
        return -self.spawn_gap

    @property
    def finish_x(self) -> float:
        return self.pit_length + self.finish_margin

    @property
    def total_length(self) -> float:
        return self.approach_length + self.pit_length + self.exit_length

    def floor_z(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        """Height of the rigid pit floor under the sand at (`x`, `y`) inside the pit."""

        def depth_fraction(to_edge: np.ndarray, ramp: float) -> np.ndarray:
            return np.ones_like(to_edge) if ramp == 0.0 else np.clip(to_edge / ramp, 0.0, 1.0)

        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        to_end = np.minimum(x, self.pit_length - x)
        to_side = self.pit_width / 2 - np.abs(y)
        fraction = np.minimum(
            depth_fraction(to_end, self.ramp_length), depth_fraction(to_side, self.side_ramp_length)
        )
        return -self.pit_depth * fraction

    @property
    def pit(self) -> Patch:
        """The patch the pit's ground fills: dug in with the ramps as its floor, or standing on the runways."""
        if self.elevated:
            return Patch(
                self.pit_length, self.pit_width, self.pit_depth, z=self.pit_depth, dug=False
            )
        ramps = self.ramp_length > 0.0 or self.side_ramp_length > 0.0
        return Patch(
            self.pit_length, self.pit_width, self.pit_depth, floor_z=self.floor_z if ramps else None
        )

    def boxes(self, sunken: bool) -> list[Box]:
        """Rigid runways, side walls and pit floor; flush with the runways unless `sunken`, which adds the ramps."""
        bottom = -(self.pit_depth + self.base_thickness)
        half_pit, half_total = self.pit_width / 2, self.pit_width / 2 + self.wall_width
        x1 = self.pit_length
        end = self.ramp_length if sunken else 0.0
        side = self.side_ramp_length if sunken else 0.0
        boxes = [
            Box.from_corners(
                "approach", (-self.approach_length, -half_total, bottom), (0.0, half_total, 0.0)
            ),
            Box.from_corners(
                "pit_floor",
                (end, -half_pit + side, bottom),
                (x1 - end, half_pit - side, -self.pit_depth if sunken else 0.0),
            ),
            Box.from_corners("wall_left", (0.0, half_pit, bottom), (x1, half_total, 0.0)),
            Box.from_corners("wall_right", (0.0, -half_total, bottom), (x1, -half_pit, 0.0)),
            Box.from_corners(
                "exit", (x1, -half_total, bottom), (x1 + self.exit_length, half_total, 0.0)
            ),
        ]
        if end > 0.0:
            boxes += [
                self._ramp("ramp_entry", "x", 0.0, end, down=True),
                self._ramp("ramp_exit", "x", x1 - end, x1, down=False),
            ]
        if side > 0.0:
            boxes += [
                self._ramp("ramp_right", "y", -half_pit, -half_pit + side, down=True),
                self._ramp("ramp_left", "y", half_pit - side, half_pit, down=False),
            ]
        return boxes

    def _ramp(self, name: str, axis: Axis, a0: float, a1: float, down: bool) -> Box:
        """Slab across the pit whose top face runs between runway level and the pit floor from `a0` to `a1`.

        Thick enough to reach below the pit floor, so overlapping corner ramps leave no gap.
        """
        run, rise = a1 - a0, self.pit_depth
        slope = math.atan2(rise, run)
        thickness = self.pit_depth + self.base_thickness
        # about y, a positive angle tilts +x down; about x, a positive angle tilts +y up
        if axis == "x":
            angle = slope if down else -slope
            top = ((a0 + a1) / 2, 0.0, -rise / 2)
            size = (math.hypot(run, rise), self.pit_width, thickness)
        else:
            angle = -slope if down else slope
            top = (self.pit_length / 2, (a0 + a1) / 2, -rise / 2)
            size = (self.pit_length, math.hypot(run, rise), thickness)
        turn: Axis = "y" if axis == "x" else "x"  # a ramp along x turns about y
        normal = _rotation_matrix(turn, angle) @ np.array([0.0, 0.0, 1.0])  # upward normal
        center = tuple(float(t - thickness / 2 * n) for t, n in zip(top, normal, strict=True))
        return Box(name, size, (center[0], center[1], center[2]), turn, angle)
