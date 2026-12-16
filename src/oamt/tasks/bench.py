"""What the benchmark sets on any robot's rough velocity task: PhysX, no height scan, and the compliant grounds."""

from typing import cast

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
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
# Robot friction, one per env as in legged_gym (whose range is 0.5-1.25), down to 0.3 like Isaac Lab's Spot; the
# ground's 1.0 under "multiply" makes it the contact's. Ice (0.1) stays below, out of distribution.
DR_STATIC_FRICTION = (0.3, 1.2)
DR_DYNAMIC_FRICTION = (0.3, 1.0)
# Friction levels of the slippery flat tiles, which cap the contact's ("min" combine), and the share of the flat
# tiles that are slippery. Within the robot range, so the ice stays out of distribution here too.
DR_TILE_FRICTION = [0.3, 0.45, 0.6]
SLIPPERY_SHARE = 0.5


@configclass
class EventsCfgTiles(EventsCfg):
    newton_tiles_like_physx = EventTerm(func=oamt_mdp.newton_tiles_like_physx, mode="startup")


def blind_on_physx(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    physics = cfg.sim.physics
    assert isinstance(physics, RoughPhysicsCfg)
    # the rough preset picks Newton; the project trains on PhysX (the preset field is typed loosely)
    physics.default = physics.ovphysx
    # Newton: the elliptic cone holds mu in every direction as PhysX does (pyramidal: about mu / sqrt(2) diagonally);
    # impratio stiffens the friction rows so a foot below the limit holds instead of creeping
    physics.newton_mjwarp.solver_cfg.cone = "elliptic"
    physics.newton_mjwarp.solver_cfg.impratio = 100.0
    cfg.scene.height_scanner = None
    cfg.observations.policy.height_scan = None


def use_mixed_ground(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    """Rough terrain plus flat compliant tiles in 6 of its 20 curriculum columns, and randomized friction.

    Half the flat tiles are slippery; the robot's friction is drawn once per env.
    """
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
        friction=list(DR_TILE_FRICTION),
        slippery_share=SLIPPERY_SHARE,
    )
    # the robot's shapes bind no material and take this default: slippery tiles cap it (`slippery_material`)
    cfg.sim.physics_material = replace(cfg.sim.physics_material, friction_combine_mode="min")
    term = cfg.events.physics_material
    term.func = oamt_mdp.robot_friction
    term.params = {
        "static_friction_range": DR_STATIC_FRICTION,
        "dynamic_friction_range": DR_DYNAMIC_FRICTION,
    }


def use_varied_flat_ground(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    """The Mixed ground's flat tiles alone: their stiffness, slippery share and robot friction, but no height differences."""
    use_mixed_ground(cfg)
    terrain = cfg.scene.terrain
    assert terrain.terrain_generator is not None
    terrain.terrain_generator.sub_terrains = {COMPLIANT_TILE: SunkenFlatTerrainCfg(proportion=1.0)}
    # every row is equally hard: spawn on all of them and drop the curriculum
    terrain.max_init_terrain_level = None
    cfg.curriculum.terrain_levels = None
