"""Flat ground of square tiles with per-tile contact compliance, authored for PhysX and Newton alike.

Each tile is a static box with its own material; a single level spawns one seamless box.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.sim.spawners.materials import (
    RigidBodyMaterialBaseCfg,
    RigidBodyMaterialFragment,
    UsdPhysicsRigidBodyMaterialCfg,
)
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass, validate
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg
from isaaclab_physx.sim.spawners.materials import PhysxMaterialCfg

from oamt.terrain import layout

_COLOR_SOFT = (0.72, 0.52, 0.30)
_COLOR_STIFF = (0.55, 0.55, 0.52)
_COLOR_RIGID = (0.35, 0.35, 0.38)
_COLOR_STIFFNESS_RANGE = (1.0e3, 1.0e6)


def _tile_color(stiffness: float) -> tuple[float, float, float]:
    if stiffness <= 0.0:
        return _COLOR_RIGID
    lo, hi = _COLOR_STIFFNESS_RANGE
    t = min(max(math.log(stiffness / lo) / math.log(hi / lo), 0.0), 1.0)
    r, g, b = (s + t * (h - s) for s, h in zip(_COLOR_SOFT, _COLOR_STIFF, strict=True))
    return r, g, b


def tile_prim_name(row: int, col: int, stiffness: float) -> str:
    """Soft tiles are named apart so `mujoco_contacts.soft_tiles_like_physx` can find them."""
    return f"{'soft' if stiffness > 0.0 else 'rigid'}_{row}_{col}"


def tile_material(
    base: RigidBodyMaterialBaseCfg, stiffness: float, damping: float
) -> list[RigidBodyMaterialFragment]:
    """The base friction plus the compliance of both backends."""
    physx = PhysxMaterialCfg(
        compliant_contact_stiffness=stiffness,
        compliant_contact_damping=damping,
        friction_combine_mode=getattr(base, "friction_combine_mode", None),
        restitution_combine_mode=getattr(base, "restitution_combine_mode", None),
    )
    soft = stiffness > 0.0
    newton = NewtonMaterialCfg(
        contact_stiffness=stiffness if soft else None, contact_damping=damping if soft else None
    )
    usd = UsdPhysicsRigidBodyMaterialCfg(
        static_friction=base.static_friction,
        dynamic_friction=base.dynamic_friction,
        restitution=base.restitution,
    )
    return [usd, physx, newton]


def spawn_tile(
    prim_path: str,
    material: RigidBodyMaterialBaseCfg,
    center_xy: tuple[float, float],
    size_xy: tuple[float, float],
    thickness: float,
    stiffness: float,
    damping: float,
) -> None:
    """Static box with its top face at z = 0."""
    from isaaclab.sim.spawners.shapes import spawn_cuboid  # noqa: PLC0415  # loads pxr, which must wait for Kit on Isaac Sim

    cfg = sim_utils.CuboidCfg(
        size=(size_xy[0], size_xy[1], thickness),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        physics_material=tile_material(material, stiffness, damping),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_tile_color(stiffness)),
    )
    spawn_cuboid(prim_path, cfg, translation=(center_xy[0], center_xy[1], -0.5 * thickness))


_COLOR_SAND = (0.80, 0.70, 0.48)
_COLOR_RIM = (0.45, 0.45, 0.45)
SAND_SURFACE_THICKNESS = 0.02  # [m] of the collision-free sand surface box


def spawn_sand_pit(
    prim_path: str,
    material: RigidBodyMaterialBaseCfg,
    center_xy: tuple[float, float],
    size_xy: tuple[float, float],
    depth: float,
    rim: float,
    thickness: float,
) -> None:
    """A rigid pit filling a tile, its rim's top at z = 0; the RFT sand fills it virtually (`oamt.sand.rft_action`).

    Under `prim_path`: the floor, `depth` down (its top at -depth, `thickness` thick); four walls `rim` wide along the
    tile's edges, from the floor up to z = 0; and the sand's surface, a thin box with no collision inside the rim,
    its top at z = 0. Physics never sees the surface, but the multi-mesh ray casters (the height scans) and the
    renderer do: they see the sand, not the pit.
    """
    from isaaclab.sim.spawners.shapes import spawn_cuboid  # noqa: PLC0415  # loads pxr, which must wait for Kit on Isaac Sim

    (cx, cy), (sx, sy) = center_xy, size_xy
    physics = tile_material(material, 0.0, 0.0)

    def box(
        name: str,
        offset: tuple[float, float],
        size: tuple[float, float, float],
        z_top: float,
        collide: bool,
    ) -> None:
        cfg = sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)
            if collide
            else None,
            physics_material=physics if collide else None,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=_COLOR_RIM if collide else _COLOR_SAND
            ),
        )
        center = (cx + offset[0], cy + offset[1], z_top - size[2] / 2)
        spawn_cuboid(f"{prim_path}/{name}", cfg, translation=center)

    box("floor", (0.0, 0.0), (sx, sy, thickness), -depth, True)
    for name, offset, size in (
        ("rim_x0", (-(sx - rim) / 2, 0.0), (rim, sy, depth)),
        ("rim_x1", ((sx - rim) / 2, 0.0), (rim, sy, depth)),
        ("rim_y0", (0.0, -(sy - rim) / 2), (sx - 2 * rim, rim, depth)),
        ("rim_y1", (0.0, (sy - rim) / 2), (sx - 2 * rim, rim, depth)),
    ):
        box(name, offset, size, 0.0, True)
    inner = (sx - 2 * rim, sy - 2 * rim, SAND_SURFACE_THICKNESS)
    box("surface", (0.0, 0.0), inner, 0.0, False)


class TileTerrainImporter(TerrainImporter):
    cfg: TileTerrainImporterCfg
    tile_level: torch.Tensor  # (num_rows, num_cols) index into cfg.stiffness
    tile_stiffness: torch.Tensor  # (num_rows, num_cols) [N/m]

    def __init__(self, cfg: TileTerrainImporterCfg) -> None:
        # TerrainImporter.__init__ only knows the built-in terrain types; this sets the same attributes.
        validate(cfg)
        if cfg.num_rows < 1 or cfg.num_cols < 1 or cfg.tile_size <= 0.0 or cfg.thickness <= 0.0:
            raise ValueError("Need num_rows, num_cols >= 1 and tile_size, thickness > 0.")
        self.cfg = cfg
        sim = sim_utils.SimulationContext.instance()
        assert sim is not None
        self.device = sim.device
        self.terrain_prim_paths = []
        self._terrain_flat_patches = {}

        stiffness, damping = layout.contact_levels(cfg.stiffness, cfg.damping)
        levels = layout.tile_levels(len(stiffness), cfg.num_rows, cfg.num_cols, cfg.layout_seed)
        self.tile_level = torch.tensor(levels, device=self.device)
        self.tile_stiffness = torch.tensor(stiffness[levels], device=self.device, dtype=torch.float)
        x_min, y_min = layout.grid_min(cfg.num_rows, cfg.num_cols, (cfg.tile_size, cfg.tile_size))
        b, size = cfg.border_width, cfg.tile_size
        if len(stiffness) == 1:
            name = tile_prim_name(0, 0, stiffness[0])
            self._spawn(
                name, x_min - b, -x_min + b, y_min - b, -y_min + b, stiffness[0], damping[0]
            )
        else:
            for i in range(cfg.num_rows):
                for j in range(cfg.num_cols):
                    # outer tiles extend over the border
                    x0 = x_min + i * size - (b if i == 0 else 0.0)
                    x1 = x_min + (i + 1) * size + (b if i == cfg.num_rows - 1 else 0.0)
                    y0 = y_min + j * size - (b if j == 0 else 0.0)
                    y1 = y_min + (j + 1) * size + (b if j == cfg.num_cols - 1 else 0.0)
                    k, c = stiffness[levels[i, j]], damping[levels[i, j]]
                    self._spawn(tile_prim_name(i, j, k), x0, x1, y0, y1, k, c)

        origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        origins[..., 0] = x_min + (np.arange(cfg.num_rows)[:, None] + 0.5) * size
        origins[..., 1] = y_min + (np.arange(cfg.num_cols)[None, :] + 0.5) * size
        self.configure_env_origins(origins)
        self.set_debug_vis(self.cfg.debug_vis)

    def stiffness_at(self, positions_w: torch.Tensor) -> torch.Tensor:
        """Stiffness [N/m] of the ground below world positions, (..., 2|3) -> (...)."""
        size = self.cfg.tile_size
        return layout.tile_value(self.tile_stiffness, positions_w, (size, size))

    def _compute_env_origins_curriculum(self, num_envs: int, origins: torch.Tensor) -> torch.Tensor:
        # the parent picks rows at random; spread envs evenly over the tiles instead
        num_rows, num_cols = origins.shape[:2]
        self.max_terrain_level = num_rows
        self.terrain_levels, self.terrain_types = layout.balanced_assignment(
            num_envs, num_rows, num_cols, self.device
        )
        return origins[self.terrain_levels, self.terrain_types].clone()

    def _spawn(
        self,
        name: str,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        stiffness: float,
        damping: float,
    ) -> None:
        prim_path = f"{self.cfg.prim_path}/{name}"
        center, size = (0.5 * (x0 + x1), 0.5 * (y0 + y1)), (x1 - x0, y1 - y0)
        spawn_tile(
            prim_path,
            self.cfg.physics_material,
            center,
            size,
            self.cfg.thickness,
            stiffness,
            damping,
        )
        self.terrain_prim_paths.append(prim_path)


@configclass
class TileTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = TileTerrainImporter
    terrain_type: str = "tiles"  # label only; the importer spawns the boxes itself
    physics_material: RigidBodyMaterialBaseCfg = RigidBodyMaterialBaseCfg()
    visual_material: None = None  # tiles are coloured by stiffness

    num_rows: int = 4
    num_cols: int = 4
    tile_size: float = 16.0  # [m]
    border_width: float = 30.0  # [m] extra ground around the grid
    thickness: float = 1.0  # [m]

    stiffness: list[float] = [0.0]  # [N/m], 0 = rigid; the count must divide num_rows * num_cols
    damping: list[float] = [0.0]  # [N s/m], one per level or a single value
    layout_seed: int = 0
