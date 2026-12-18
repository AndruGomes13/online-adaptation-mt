"""Flat ground of square blocks, one per (stiffness, friction) pair, authored for PhysX and Newton alike."""

from __future__ import annotations

import math
from typing import cast

import isaaclab.sim as sim_utils
import numpy as np
import trimesh
from isaaclab.sim.spawners.materials import (
    RigidBodyMaterialBaseCfg,
    RigidBodyMaterialFragment,
    UsdPhysicsRigidBodyMaterialCfg,
)
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass, replace, validate
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg
from isaaclab_physx.sim.spawners.materials import PhysxMaterialCfg

from oamt.terrain.heightmap import box_mesh

_COLOR_SOFT = (0.72, 0.52, 0.30)
_COLOR_STIFF = (0.55, 0.55, 0.52)
_COLOR_RIGID = (0.35, 0.35, 0.38)
_COLOR_ICE = (0.78, 0.9, 0.98)
_COLOR_STIFFNESS_RANGE = (1.0e3, 1.0e6)
THICKNESS = 1.0  # [m]


def _mix(
    a: tuple[float, float, float], b: tuple[float, float, float], t: float
) -> tuple[float, float, float]:
    return cast(
        tuple[float, float, float], tuple(x + t * (y - x) for x, y in zip(a, b, strict=True))
    )


def _block_color(stiffness: float, friction: float) -> tuple[float, float, float]:
    """By stiffness, then tinted toward ice the lower the friction."""
    if stiffness <= 0.0:
        color = _COLOR_RIGID
    else:
        lo, hi = _COLOR_STIFFNESS_RANGE
        t = min(max(math.log(stiffness / lo) / math.log(hi / lo), 0.0), 1.0)
        color = _mix(_COLOR_SOFT, _COLOR_STIFF, t)
    return _mix(color, _COLOR_ICE, min(max(1.0 - friction, 0.0), 1.0))


def compliant_material(
    base: RigidBodyMaterialBaseCfg, stiffness: float, damping: float
) -> list[RigidBodyMaterialFragment]:
    """The base friction plus the compliance of both backends; with no stiffness, their rigid contact.

    A rigid material authors no stiffness: Newton would read PhysX's 0 (rigid) as a contact without a spring.
    """
    soft = stiffness > 0.0
    physx = PhysxMaterialCfg(
        compliant_contact_stiffness=stiffness if soft else None,
        compliant_contact_damping=damping if soft else None,
        friction_combine_mode=getattr(base, "friction_combine_mode", None),
        restitution_combine_mode=getattr(base, "restitution_combine_mode", None),
    )
    newton = NewtonMaterialCfg(
        contact_stiffness=stiffness if soft else None, contact_damping=damping if soft else None
    )
    usd = UsdPhysicsRigidBodyMaterialCfg(
        static_friction=base.static_friction,
        dynamic_friction=base.dynamic_friction,
        restitution=base.restitution,
    )
    return [usd, physx, newton]


class BlockTerrainImporter(TerrainImporter):
    """Block (i, j) has the i-th stiffness and the j-th friction, its top at z = 0."""

    cfg: BlockTerrainImporterCfg
    surface_meshes: list[trimesh.Trimesh]  # world frame, for `oamt.terrain.heightmap`

    def __init__(self, cfg: BlockTerrainImporterCfg) -> None:
        from isaaclab.sim.spawners.shapes import spawn_cuboid  # noqa: PLC0415  # loads pxr, which must wait for Kit on Isaac Sim

        # TerrainImporter.__init__ only knows the built-in terrain types; this sets the same attributes.
        validate(cfg)
        self.cfg = cfg
        sim = sim_utils.SimulationContext.instance()
        assert sim is not None
        self.device = sim.device
        self.terrain_prim_paths = []
        self._terrain_flat_patches = {}
        self.surface_meshes = []

        size = (cfg.block_size, cfg.block_size, THICKNESS)
        rows, cols = len(cfg.stiffness), len(cfg.friction)
        origins = np.zeros((rows, cols, 3))
        origins[..., 0] = (np.arange(rows)[:, None] - (rows - 1) / 2) * cfg.block_size
        origins[..., 1] = (np.arange(cols)[None, :] - (cols - 1) / 2) * cfg.block_size
        for i, (k, c) in enumerate(zip(cfg.stiffness, cfg.damping, strict=True)):
            for j, (static, dynamic) in enumerate(cfg.friction):
                friction = replace(
                    cfg.physics_material, static_friction=static, dynamic_friction=dynamic
                )
                block = sim_utils.CuboidCfg(
                    size=size,
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    physics_material=compliant_material(friction, k, c),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=_block_color(k, dynamic)
                    ),
                )
                # the soft blocks are named apart so `mujoco_contacts` can find them
                prim_path = f"{cfg.prim_path}/{'soft' if k > 0.0 else 'rigid'}_{i}_{j}"
                center = (origins[i, j, 0], origins[i, j, 1], -THICKNESS / 2)
                spawn_cuboid(prim_path, block, translation=center)
                self.terrain_prim_paths.append(prim_path)
                self.surface_meshes.append(box_mesh(size, center))
        self.configure_env_origins(origins)
        self.set_debug_vis(cfg.debug_vis)


@configclass
class BlockTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = BlockTerrainImporter
    terrain_type: str = "blocks"  # label only; the importer spawns the blocks itself
    physics_material: RigidBodyMaterialBaseCfg = RigidBodyMaterialBaseCfg()
    visual_material: None = None  # blocks are coloured by stiffness and friction

    block_size: float = 10.0  # [m]
    stiffness: list[float] = [0.0]  # [N/m], 0 = rigid
    damping: list[float] = [0.0]  # [N s/m], one per stiffness
    friction: list[tuple[float, float]] = [(1.0, 1.0)]  # (static, dynamic)
