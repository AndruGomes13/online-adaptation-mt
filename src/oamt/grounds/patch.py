"""The volume of ground a ground fills: a rectangle in the env frame, from its floor up to its surface."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Patch:
    """A rectangle of ground in the env frame: the surface at height `z`, a floor `depth` below it.

    It spans x from `x` to `x + length`, and `width` along y centred on `y`. Two optional profiles shape it:
    `floor_z` gives the floor's env-frame height at (x, y) (the strip's ramps), and `edge` slopes the surface
    down to the floor over that distance from the sides, as on a pile. A ground that cannot follow a profile
    refuses the patch (`require_box`).
    """

    length: float
    width: float
    depth: float
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    floor_z: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    edge: float = 0.0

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

    def surface_z(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Env-frame height of the surface at (x, y): `z`, sloping down to the floor over `edge` at the sides."""
        if self.edge == 0.0:
            return torch.full_like(x, self.z)
        to_end = torch.minimum(x - self.x, self.x + self.length - x)
        to_side = torch.minimum(to_end, self.width / 2 - (y - self.y).abs())
        return self.z - self.depth * (1.0 - (to_side / self.edge).clamp(0.0, 1.0))

    def inside(self, points: np.ndarray) -> np.ndarray:
        """Mask of `points` (N, 3) between the floor and the surface."""
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        floor = self.z - self.depth if self.floor_z is None else self.floor_z(x, y)
        surface = self.surface_z(torch.as_tensor(x), torch.as_tensor(y)).numpy()
        return (z > floor) & (z < surface)
