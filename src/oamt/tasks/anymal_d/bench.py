"""The benchmark grounds every method trains on: flat, compliant tiles, rough, and rough with compliant columns.

Upstream: robotic_world_model `config/anymal_d_bench/` (newton-eval, #25).
"""

from typing import cast

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg import (
    AnymalDRoughPPORunnerCfg,
)
from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import EventsCfg, RoughPhysicsCfg

from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.anymal_d.common import ObservationsCfgRwm, RewardsCfgTrain, pin_joint_order
from oamt.terrain.mixed import COMPLIANT_TILE, MixedTerrainImporterCfg, SunkenFlatTerrainCfg
from oamt.terrain.tiles import TileTerrainImporterCfg

# Ground compliance levels [N/m]; damping scales with sqrt(k) to keep the damping ratio of the soft level.
HARD_STIFFNESS = 0.0
SOFT_STIFFNESS, SOFT_DAMPING = 5.0e3, 150.0
DR_STIFFNESS = [5.0e3, 1.0e4, 2.0e4, 5.0e4, 1.0e5, 2.0e5, 5.0e5, HARD_STIFFNESS]
DR_DAMPING = [SOFT_DAMPING * (k / SOFT_STIFFNESS) ** 0.5 if k > 0.0 else 0.0 for k in DR_STIFFNESS]


@configclass
class BenchRoughEnvCfg(AnymalDRoughEnvCfg):
    """Benchmark base: the rough task with the blind flat observation and the rough rewards."""

    observations: ObservationsCfgRwm = ObservationsCfgRwm()
    rewards: RewardsCfgTrain = RewardsCfgTrain()

    def __post_init__(self) -> None:
        super().__post_init__()
        physics = self.sim.physics
        assert isinstance(physics, RoughPhysicsCfg)
        # the rough preset picks Newton; the project trains on PhysX (the preset field is typed loosely)
        physics.default = physics.ovphysx
        pin_joint_order(self)
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None


@configclass
class BenchFlatEnvCfg(BenchRoughEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None


@configclass
class EventsCfgTiles(EventsCfg):
    newton_soft_tiles = EventTerm(func=oamt_mdp.newton_soft_tiles, mode="startup")


@configclass
class BenchCompliantEnvCfg(BenchFlatEnvCfg):
    """Flat tiles with the contact stiffness randomized soft -> rigid."""

    events: EventsCfgTiles = EventsCfgTiles()

    def __post_init__(self) -> None:
        super().__post_init__()
        terrain = self.scene.terrain
        self.scene.terrain = TileTerrainImporterCfg(
            prim_path=terrain.prim_path,
            physics_material=cast(RigidBodyMaterialBaseCfg, terrain.physics_material),
            stiffness=list(DR_STIFFNESS),
            damping=list(DR_DAMPING),
        )


@configclass
class BenchCompliantHardEnvCfg(BenchCompliantEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        terrain = self.scene.terrain
        assert isinstance(terrain, TileTerrainImporterCfg)
        terrain.stiffness, terrain.damping = [HARD_STIFFNESS], [0.0]


@configclass
class BenchCompliantSoftEnvCfg(BenchCompliantEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        terrain = self.scene.terrain
        assert isinstance(terrain, TileTerrainImporterCfg)
        terrain.stiffness, terrain.damping = [SOFT_STIFFNESS], [SOFT_DAMPING]


@configclass
class BenchMixedEnvCfg(BenchRoughEnvCfg):
    """Rough terrain plus flat compliant tiles in 6 of its 20 curriculum columns."""

    events: EventsCfgTiles = EventsCfgTiles()

    def __post_init__(self) -> None:
        super().__post_init__()
        # configclass deep-copies the generator, so adding a sub-terrain leaves ROUGH_TERRAINS_CFG alone
        terrain = self.scene.terrain
        assert terrain.terrain_generator is not None
        terrain.terrain_generator.sub_terrains[COMPLIANT_TILE] = SunkenFlatTerrainCfg(
            proportion=0.5
        )
        self.scene.terrain = MixedTerrainImporterCfg(
            prim_path=terrain.prim_path,
            terrain_generator=terrain.terrain_generator,
            max_init_terrain_level=terrain.max_init_terrain_level,
            collision_group=terrain.collision_group,
            physics_material=cast(RigidBodyMaterialBaseCfg, terrain.physics_material),
            visual_material=terrain.visual_material,
            stiffness=list(DR_STIFFNESS),
            damping=list(DR_DAMPING),
        )


@configclass
class BenchPPORunnerCfg(AnymalDRoughPPORunnerCfg):
    max_iterations = 1500


@configclass
class BenchFlatPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_bench_flat"


@configclass
class BenchCompliantPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_bench_compliant"


@configclass
class BenchRoughPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough"


@configclass
class BenchMixedPPORunnerCfg(BenchPPORunnerCfg):
    # TODO: give the critic RMA phase 1's privileged groups (`env_factors`, `height_scan`; the env must build them, as
    # BenchMixedRmaEnvCfg does), so that PPO vs RMA compares the actors and not the critics.
    experiment_name = "anymal_d_bench_mixed"
