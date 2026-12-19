"""A lane of ground segments along +x: each its own stiffness and friction, or a ramp; every robot starts at x = 0.

The regime-switch scenario walks it: rigid, soft, slippery, rigid, a ramp up, a plateau.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import numpy as np
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass, replace, validate

from oamt.terrain.blocks import THICKNESS, compliant_material

# name, length [m], stiffness [N/m] (0 rigid), damping [N s/m], friction (static = dynamic), rise [m]
Segment = tuple[str, float, float, float, float, float]
REGIMES: list[Segment] = [
    ("rigid", 10.0, 0.0, 0.0, 0.8, 0.0),
    ("soft", 8.0, 5.0e3, 150.0, 0.8, 0.0),
    ("slippery", 8.0, 0.0, 0.0, 0.25, 0.0),
    ("rigid2", 6.0, 0.0, 0.0, 0.8, 0.0),
    ("ramp", 6.0, 0.0, 0.0, 0.8, 0.9),  # 15% grade
    ("plateau", 30.0, 0.0, 0.0, 0.8, 0.0),  # long enough that no robot reaches the end in 70 s
]
START = 1.0  # [m] the robots' x at the start, on the first segment


class LaneTerrainImporter(TerrainImporter):
    cfg: LaneTerrainImporterCfg

    def __init__(self, cfg: LaneTerrainImporterCfg) -> None:
        from isaaclab.sim.spawners.shapes import spawn_cuboid  # noqa: PLC0415  # loads pxr after Kit

        validate(cfg)
        self.cfg = cfg
        sim = sim_utils.SimulationContext.instance()
        assert sim is not None
        self.device = sim.device
        self.terrain_prim_paths = []
        self._terrain_flat_patches = {}
        x, z = 0.0, 0.0
        for i, (name, length, k, c, mu, rise) in enumerate(cfg.segments):
            friction = replace(cfg.physics_material, static_friction=mu, dynamic_friction=mu)
            pitch = math.atan2(rise, length)
            size = (math.hypot(length, rise), cfg.width, THICKNESS)
            # the top face's middle at (x + length / 2, z + rise / 2), the box below it along its normal
            normal = (-math.sin(pitch), math.cos(pitch))
            center = (
                x + length / 2 - normal[0] * THICKNESS / 2,
                0.0,
                z + rise / 2 - normal[1] * THICKNESS / 2,
            )
            quat = (0.0, math.sin(-pitch / 2), 0.0, math.cos(-pitch / 2))  # (x, y, z, w) about y
            block = sim_utils.CuboidCfg(
                size=size,
                collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                physics_material=compliant_material(friction, k, c),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=cfg.colors.get(name, (0.4, 0.4, 0.4))
                ),
            )
            prim_path = f"{cfg.prim_path}/{'soft' if k > 0 else 'rigid'}_{i}_{name}"
            spawn_cuboid(prim_path, block, translation=center, orientation=quat)
            self.terrain_prim_paths.append(prim_path)
            x += length
            z += rise
        self.configure_env_origins(np.array([[[START, 0.0, 0.0]]]))
        self.set_debug_vis(cfg.debug_vis)


def segment_at(x: np.ndarray | float, segments: list[Segment] = REGIMES) -> list[str]:
    """Name of the segment under each x [m]."""
    edges = np.cumsum([s[1] for s in segments])
    idx = np.clip(np.searchsorted(edges, np.atleast_1d(x)), 0, len(segments) - 1)
    return [segments[i][0] for i in idx]


@configclass
class LaneTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = LaneTerrainImporter
    terrain_type: str = "lane"
    physics_material: RigidBodyMaterialBaseCfg = RigidBodyMaterialBaseCfg()
    visual_material: None = None
    segments: list[Segment] = REGIMES
    width: float = 12.0  # [m]
    colors: dict[str, tuple[float, float, float]] = {
        "rigid": (0.35, 0.35, 0.38),
        "soft": (0.72, 0.52, 0.30),
        "slippery": (0.78, 0.9, 0.98),
        "rigid2": (0.35, 0.35, 0.38),
        "ramp": (0.5, 0.45, 0.4),
        "plateau": (0.35, 0.35, 0.38),
    }
