"""What the benchmark sets on any robot's rough velocity task: PhysX, no height scan, and the compliant grounds."""

from typing import cast

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    EventsCfg,
    LocomotionVelocityRoughEnvCfg,
    RoughPhysicsCfg,
)

from oamt.tasks import mdp as oamt_mdp
from oamt.terrain.mixed import COMPLIANT_TILE, MixedTerrainImporterCfg, SunkenFlatTerrainCfg

# Ground compliance levels [N/m]; damping scales with sqrt(k) to keep the damping ratio of the soft level.
HARD_STIFFNESS = 0.0
SOFT_STIFFNESS, SOFT_DAMPING = 5.0e3, 150.0
DR_STIFFNESS = [5.0e3, 1.0e4, 2.0e4, 5.0e4, 1.0e5, 2.0e5, 5.0e5, HARD_STIFFNESS]
DR_DAMPING = [SOFT_DAMPING * (k / SOFT_STIFFNESS) ** 0.5 if k > 0.0 else 0.0 for k in DR_STIFFNESS]


@configclass
class EventsCfgTiles(EventsCfg):
    newton_soft_tiles = EventTerm(func=oamt_mdp.newton_soft_tiles, mode="startup")


def blind_on_physx(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    physics = cfg.sim.physics
    assert isinstance(physics, RoughPhysicsCfg)
    # the rough preset picks Newton; the project trains on PhysX (the preset field is typed loosely)
    physics.default = physics.ovphysx
    cfg.scene.height_scanner = None
    cfg.observations.policy.height_scan = None


def use_mixed_ground(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    """Rough terrain plus flat compliant tiles in 6 of its 20 curriculum columns."""
    # configclass deep-copies the generator, so adding a sub-terrain leaves ROUGH_TERRAINS_CFG alone
    terrain = cfg.scene.terrain
    assert terrain.terrain_generator is not None
    terrain.terrain_generator.sub_terrains[COMPLIANT_TILE] = SunkenFlatTerrainCfg(proportion=0.5)
    cfg.scene.terrain = MixedTerrainImporterCfg(
        prim_path=terrain.prim_path,
        terrain_generator=terrain.terrain_generator,
        max_init_terrain_level=terrain.max_init_terrain_level,
        collision_group=terrain.collision_group,
        physics_material=cast(RigidBodyMaterialBaseCfg, terrain.physics_material),
        visual_material=terrain.visual_material,
        stiffness=list(DR_STIFFNESS),
        damping=list(DR_DAMPING),
    )
