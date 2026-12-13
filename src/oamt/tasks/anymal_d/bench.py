"""The benchmark grounds: flat, compliant tiles, rough, rough with compliant columns, and that plus sand pits.

Upstream: robotic_world_model `config/anymal_d_bench/` (newton-eval, #25).
"""

from typing import cast

from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg import (
    AnymalDRoughPPORunnerCfg,
)
from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg
from isaaclab_tasks.core.velocity.mdp.symmetry import anymal

from oamt.grounds.soil import Foot
from oamt.sand.rft_action import RFTBodyCfg, SphereColliderCfg
from oamt.tasks.anymal_d.common import (
    FOOT,
    FOOT_NAMES,
    ObservationsCfgRwm,
    RewardsCfgTrain,
    pin_joint_order,
)
from oamt.tasks.bench import (
    DR_DAMPING,
    DR_STIFFNESS,
    HARD_STIFFNESS,
    SOFT_DAMPING,
    SOFT_STIFFNESS,
    EventsCfgTiles,
    add_sand_pits,
    blind_on_physx,
    use_mixed_ground,
)
from oamt.tasks.perception import PERCEPTIVE_OBS_GROUPS, add_perception, anymal_symmetric_states
from oamt.tasks.symmetry import use_symmetry
from oamt.terrain.tiles import TileTerrainImporterCfg


@configclass
class BenchRoughEnvCfg(AnymalDRoughEnvCfg):
    """Benchmark base: the rough task with the blind flat observation and the rough rewards."""

    observations: ObservationsCfgRwm = ObservationsCfgRwm()
    rewards: RewardsCfgTrain = RewardsCfgTrain()
    foot: Foot = FOOT
    perception_body: str = "base"  # the height map's centre (`oamt.tasks.perception`)

    def __post_init__(self) -> None:
        super().__post_init__()
        blind_on_physx(self)
        pin_joint_order(self)
        # Isaac Lab's symmetry function mirrors in the robot's joint order: PhysX's, which is `JOINT_NAMES`
        self.scene.robot.joint_ordering = "physx"


@configclass
class BenchFlatEnvCfg(BenchRoughEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None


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
    events: EventsCfgTiles = EventsCfgTiles()

    def __post_init__(self) -> None:
        super().__post_init__()
        use_mixed_ground(self)


BenchFlatSymEnvCfg = BenchFlatEnvCfg  # the runner adds the symmetry
BenchMixedSymEnvCfg = BenchMixedEnvCfg  # the runner adds the symmetry


@configclass
class BenchMixedPerceptiveEnvCfg(BenchMixedEnvCfg):
    """The blind task plus the `perception` group, the height map around the base."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_perception(self, self.perception_body)


# the sand acts on the spherical feet
SAND_BODIES = [
    RFTBodyCfg(body_names=list(FOOT_NAMES), collider=SphereColliderCfg(radius=FOOT.radius))
]


@configclass
class BenchMixedSandEnvCfg(BenchMixedEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_sand_pits(self, SAND_BODIES, "base")


@configclass
class BenchPPORunnerCfg(AnymalDRoughPPORunnerCfg):
    max_iterations = 1500


@configclass
class BenchFlatPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_bench_flat"


@configclass
class BenchFlatSymPPORunnerCfg(BenchFlatPPORunnerCfg):
    experiment_name = "anymal_d_bench_flat_sym"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        use_symmetry(self, anymal.compute_symmetric_states)


@configclass
class BenchCompliantPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_bench_compliant"


@configclass
class BenchRoughPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough"


@configclass
class BenchMixedPPORunnerCfg(BenchPPORunnerCfg):
    # TODO: give the critic RMA phase 1's privileged groups (`env_factors`, `height_scan`; the env must build them, as
    # RMA's Mixed env does), so that PPO vs RMA compares the actors and not the critics.
    experiment_name = "anymal_d_bench_mixed"


@configclass
class BenchMixedSymPPORunnerCfg(BenchMixedPPORunnerCfg):
    experiment_name = "anymal_d_bench_mixed_sym"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        use_symmetry(self, anymal.compute_symmetric_states)


@configclass
class BenchMixedPerceptivePPORunnerCfg(BenchMixedPPORunnerCfg):
    experiment_name = "anymal_d_bench_mixed_perceptive"
    obs_groups = PERCEPTIVE_OBS_GROUPS

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        use_symmetry(self, anymal_symmetric_states)


@configclass
class BenchMixedSandPPORunnerCfg(BenchMixedPPORunnerCfg):
    experiment_name = "anymal_d_bench_mixed_sand"
