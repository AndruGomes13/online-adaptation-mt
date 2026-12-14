"""What the benchmark sets on any robot's rough velocity task: PhysX, no height scan, the compliant grounds and sand."""

from typing import cast

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    EventsCfg,
    LocomotionVelocityRoughEnvCfg,
    RoughPhysicsCfg,
)

from oamt.sand import contacts as sand_contacts
from oamt.sand.rft_action import ElastoplasticCfg, RFTBodyCfg, RFTSandActionCfg, SandBedCfg
from oamt.tasks import mdp as oamt_mdp
from oamt.terrain.mixed import (
    COMPLIANT_TILE,
    SAND_TILE,
    MixedTerrainImporterCfg,
    SunkenFlatTerrainCfg,
)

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


# The sand material per env. Under a 3.15 cm sphere (the USD's ANYmal-D foot), rho_c 600-670 at 10-30 kg sinks as far
# as the strip's MPM sand (friction 0.6), and 3200-4340 at 20-30 kg as far as its firm sand (0.9). The tasks' foot
# sphere is centred on the sole, about 3 cm below the USD's, so the foot stands about 3 cm higher than in the MPM sand.
SAND_DR = SandBedCfg(rho_c_range=(500.0, 4600.0), mu_int_range=(0.6, 0.6), mu_surf_range=(0.5, 1.0))


def add_sand_pits(
    cfg: LocomotionVelocityRoughEnvCfg, bodies: list[RFTBodyCfg], base_body: str
) -> None:
    """Turn 5 of the Mixed ground's 20 columns into sand pits (10 rough, 5 compliant, 5 sand).

    The sand acts on `bodies`; the air-time reward counts its support as contact, and the episode ends when
    `base_body` (not a sand body, so it falls through the sand) sinks below the sand's surface.
    """
    terrain = cfg.scene.terrain
    assert terrain.terrain_generator is not None
    terrain.terrain_generator.sub_terrains[SAND_TILE] = SunkenFlatTerrainCfg(proportion=0.5)
    cfg.actions.sand = RFTSandActionCfg(  # ty: ignore[missing-attribute]  # the actions cfg takes any term
        asset_name="robot",
        bodies=bodies,
        bed=SAND_DR,
        terrain=True,
        elastoplastic=ElastoplasticCfg(),
    )
    cfg.rewards.feet_air_time.func = sand_contacts.feet_air_time
    cfg.terminations.base_in_sand = DoneTerm(  # ty: ignore[missing-attribute]
        func=sand_contacts.body_below_sand,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=base_body)},
    )
