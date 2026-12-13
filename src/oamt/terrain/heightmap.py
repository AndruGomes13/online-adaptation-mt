"""A 2.5D height map of the static ground: a tensor of surface heights on a regular grid, read by bilinear lookups.

The map is rasterized once from triangle meshes (rays cast straight down), in the world frame for a generator
terrain or in the env frame for grounds every env builds alike (the strip and course boxes). Grounds that change
at runtime (the soil) are read on top of it (`oamt.grounds.base.Runtime.surface_at`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

from oamt.terrain.heightmap_kernels import cast_down

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveSceneCfg

RESOLUTION = 0.04  # [m] of the rasterized grid
MARGIN = 1.0  # [m] the map reaches past the meshes


@dataclass(frozen=True)
class HeightMap:
    """Surface heights `heights[i, j]` at (x0 + j * res, y0 + i * res); `env_frame`: queried relative to env origins."""

    heights: torch.Tensor  # (rows along y, columns along x) [m]
    x0: float
    y0: float
    res: float
    env_frame: bool = False

    def query(self, xy: torch.Tensor) -> torch.Tensor:
        """Heights at `xy` (..., 2), bilinear; points off the map read its nearest edge."""
        nrow, ncol = self.heights.shape
        h = self.heights
        return bilinear(
            xy, (self.x0, self.y0, self.res, self.res, nrow, ncol), lambda r, c: h[r, c]
        )


def bilinear(
    xy: torch.Tensor,
    grid: tuple[float, float, float, float, int, int],
    at: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Bilinear lookup at `xy` (..., 2) in a grid whose node (row, column) holds `at(row, column)`.

    `grid` is (x0, y0, dx, dy, rows, columns); points off the grid read its nearest edge.
    """
    x0, y0, dx, dy, nrow, ncol = grid
    u = ((xy[..., 0] - x0) / dx).clamp(0.0, ncol - 1)
    v = ((xy[..., 1] - y0) / dy).clamp(0.0, nrow - 1)
    c0 = u.floor().long().clamp(max=ncol - 2)
    r0 = v.floor().long().clamp(max=nrow - 2)
    fu, fv = u - c0, v - r0
    bottom = at(r0, c0) * (1.0 - fu) + at(r0, c0 + 1) * fu
    top = at(r0 + 1, c0) * (1.0 - fu) + at(r0 + 1, c0 + 1) * fu
    return bottom * (1.0 - fv) + top * fv


def rasterize(
    meshes: Sequence[trimesh.Trimesh],
    device: str | torch.device,
    res: float = RESOLUTION,
    env_frame: bool = False,
) -> HeightMap:
    """The top surface of `meshes` seen from above; cells no mesh covers read the lowest point of the meshes."""
    mesh = cast(trimesh.Trimesh, trimesh.util.concatenate(list(meshes)))
    (xmin, ymin, zmin), (xmax, ymax, zmax) = mesh.bounds
    x0, y0 = xmin - MARGIN, ymin - MARGIN
    ncol = int(np.ceil((xmax + MARGIN - x0) / res)) + 1
    nrow = int(np.ceil((ymax + MARGIN - y0) / res)) + 1
    device = str(device)
    wp_mesh = wp.Mesh(
        points=wp.array(np.asarray(mesh.vertices, np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(np.asarray(mesh.faces, np.int32).flatten(), dtype=wp.int32, device=device),
    )
    heights = wp.empty((nrow, ncol), dtype=float, device=device)
    wp.launch(
        cast_down,
        dim=(nrow, ncol),
        inputs=[wp_mesh.id, x0, y0, res, float(zmax) + 1.0, float(zmin)],
        outputs=[heights],
        device=device,
    )
    return HeightMap(wp.to_torch(heights).clone(), float(x0), float(y0), res, env_frame)


def box_mesh(
    size: Sequence[float],
    center: Sequence[float],
    quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
) -> trimesh.Trimesh:
    """A box of edges `size` [m] centred at `center`, rotated by `quat_xyzw`."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()  # scipy takes (x, y, z, w)
    transform[:3, 3] = center
    return trimesh.creation.box(extents=size, transform=transform)


def static_boxes(scene: InteractiveSceneCfg) -> list[trimesh.Trimesh]:
    """The scene's static and kinematic boxes (the strip's and course's, the grounds' slabs and walls), env frame."""
    import isaaclab.sim as sim_utils  # noqa: PLC0415  # loads pxr, which must wait for Kit on Isaac Sim
    from isaaclab.assets import RigidObjectCfg  # noqa: PLC0415

    boxes = []
    for cfg in vars(scene).values():
        if not isinstance(cfg, RigidObjectCfg) or not isinstance(cfg.spawn, sim_utils.CuboidCfg):
            continue
        rigid = cfg.spawn.rigid_props
        if rigid is not None and not getattr(rigid, "kinematic_enabled", False):
            continue  # a body that moves
        boxes.append(box_mesh(cfg.spawn.size, cfg.init_state.pos, cfg.init_state.rot))
    return boxes
