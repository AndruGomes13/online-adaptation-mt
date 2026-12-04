"""The patch of ground a material fills."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Patch:
    """A rectangle of ground in the env frame: the surface at height `z`, a floor `depth` below it.

    It spans x from `x` to `x + length`, and `width` along y centred on `y`. The floor is flat unless `floor_z`
    gives its env-frame height at env-frame (x, y), as the strip's ramps do.
    """

    length: float
    width: float
    depth: float
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    floor_z: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None

    @property
    def center(self) -> tuple[float, float]:
        """(x, y) of the middle of the patch."""
        return self.x + self.length / 2, self.y

    @property
    def bounds(self) -> tuple[Vec3, Vec3]:
        """Lower and upper corners of the box from the floor up to the surface."""
        half = self.width / 2
        lower = (self.x, self.y - half, self.z - self.depth)
        return lower, (self.x + self.length, self.y + half, self.z)

    def contains(self, pos: torch.Tensor) -> torch.Tensor:
        """Whether the points `pos` (env frame, [..., 3]) lie above the patch."""
        x, y = pos[..., 0] - self.x, pos[..., 1] - self.y
        return (x > 0.0) & (x < self.length) & (y.abs() < self.width / 2)

    def above_floor(self, points: np.ndarray) -> np.ndarray:
        """Mask of `points` (N, 3) that lie above the floor."""
        if self.floor_z is None:
            return points[:, 2] > self.z - self.depth
        return points[:, 2] > self.floor_z(points[:, 0], points[:, 1])
