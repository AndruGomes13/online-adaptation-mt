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

    It spans x from `x` to `x + length`, and `width` along y centred on `y`. The floor is flat unless `floor_z`
    gives its env-frame height at (x, y), as the strip's ramps do. The ground under the patch is its floor; a `dug`
    patch also has the ground around it as its walls, while one standing on the ground is open at its sides. A
    ground names its prims after `name`, which must be unique among the patches of an env.
    """

    length: float
    width: float
    depth: float
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    floor_z: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    name: str = "pit"
    dug: bool = True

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
        """Whether the points `pos` (env frame, [..., 2+]) lie above the patch."""
        x, y = pos[..., 0] - self.x, pos[..., 1] - self.y
        return (x > 0.0) & (x < self.length) & (y.abs() < self.width / 2)

    def sloped_surface(self, x: torch.Tensor, y: torch.Tensor, edge: float) -> torch.Tensor:
        """Height of a surface at `z` that slopes down to the floor over `edge` from the sides, as a pile's."""
        if edge == 0.0:
            return torch.full_like(x, self.z)
        to_end = torch.minimum(x - self.x, self.x + self.length - x)
        to_side = torch.minimum(to_end, self.width / 2 - (y - self.y).abs())
        return self.z - self.depth * (1.0 - (to_side / edge).clamp(0.0, 1.0))

    def inside(self, points: np.ndarray, edge: float = 0.0) -> np.ndarray:
        """Mask of `points` (N, 3) between the floor and the surface (sloped over `edge`, see `sloped_surface`)."""
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        floor = self.z - self.depth if self.floor_z is None else self.floor_z(x, y)
        surface = self.sloped_surface(torch.as_tensor(x), torch.as_tensor(y), edge).numpy()
        return (z > floor) & (z < surface)
