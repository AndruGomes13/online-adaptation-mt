"""What the benchmark sets on any robot's rough velocity task: PhysX, no height scan, the compliant grounds and sand."""

from typing import cast

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    EventsCfg,
    LocomotionVelocityRoughEnvCfg,
    RoughPhysicsCfg,
)

from oamt.sand import contacts as sand_contacts
from oamt.sand.rft_action import (
    NEWTON_SAND_MU06,
    ElastoplasticCfg,
    RFTBodyCfg,
    RFTSandActionCfg,
    SandBedCfg,
)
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


# The sand material per env, around the calibrated sand (NEWTON_SAND_MU06: rho_c 3310 kg/m^3 at mu_int 0.6, so
# xi 3.5e6 N/m^3, and mu_surf 0.8): xi from 0.6x to 1.4x of it, and the surface friction.
SAND_DR = SandBedCfg(
    rho_c_range=(2000.0, 4600.0), mu_int_range=(0.6, 0.6), mu_surf_range=(0.5, 1.0)
)


def use_mixed_sand_ground(
    cfg: LocomotionVelocityRoughEnvCfg, bodies: list[RFTBodyCfg], base_body: str
) -> None:
    """The Mixed ground plus sand pits in 5 of its 20 columns (10 rough, 5 compliant, 5 sand), 3D-RFT sand.

    The sand acts on `bodies` (the feet); the contact rewards count its support as contact, and the episode ends
    when `base_body` sinks below the sand's surface (it is not a sand body: it falls through to the pit's floor).
    """
    use_mixed_ground(cfg)
    terrain = cfg.scene.terrain
    assert terrain.terrain_generator is not None
    terrain.terrain_generator.sub_terrains[SAND_TILE] = SunkenFlatTerrainCfg(proportion=0.5)
    # elastoplastic: pure 3D-RFT chatters on the feet (`oamt.sand.rft_kernels`)
    cfg.actions.sand = RFTSandActionCfg(  # ty: ignore[missing-attribute]  # the actions cfg takes any term
        asset_name="robot",
        bodies=bodies,
        bed=SAND_DR,
        terrain=True,
        v_eps=NEWTON_SAND_MU06.v_eps,
        elastoplastic=ElastoplasticCfg(),
    )
    sand_contacts.use_sand_contacts(cfg.rewards)
    cfg.terminations.base_in_sand = DoneTerm(  # ty: ignore[missing-attribute]
        func=sand_contacts.body_below_sand,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=base_body)},
    )
