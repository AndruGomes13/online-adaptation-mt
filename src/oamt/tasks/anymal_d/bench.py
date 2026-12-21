"""The blind ANYmal-D training tasks: flat and rough ground, the latter also with randomized friction, plus RMA.

Upstream: robotic_world_model `config/anymal_d_bench/` and, for RMA, `config/anymal_d_ground/` (newton-eval, #25).
"""

from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg import (
    AnymalDRoughPPORunnerCfg,
)
from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg
from isaaclab_tasks.core.velocity.mdp.symmetry import anymal

from oamt.grounds.soil import Foot
from oamt.tasks.anymal_d.common import (
    FOOT,
    ObservationsCfgRwm,
    RewardsCfgTrain,
    full_colliders,
    pin_joint_order,
)
from oamt.tasks.bench import blind_on_physx, randomize_friction
from oamt.tasks.perception import PERCEPTIVE_OBS_GROUPS, add_perception, anymal_symmetric_states
from oamt.tasks.rma import (
    PRIVILEGED_OBS_GROUPS,
    RMA_ACTOR,
    RMA_OBS_GROUPS,
    RmaAdaptRunnerCfg,
    add_history,
    add_privileged,
)
from oamt.tasks.symmetry import use_symmetry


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
        full_colliders(self)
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
class BenchRoughRandFrictionEnvCfg(BenchRoughEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        randomize_friction(self)


@configclass
class BenchRoughPrivilegedEnvCfg(BenchRoughEnvCfg):
    """`env_factors` and the scan, which the critic and RMA's encoder read."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_privileged(self, self.perception_body)


@configclass
class BenchRoughRandFrictionPrivilegedEnvCfg(
    BenchRoughPrivilegedEnvCfg, BenchRoughRandFrictionEnvCfg
):
    """The same with the friction in `env_factors`."""


@configclass
class BenchRoughPerceptiveEnvCfg(BenchRoughEnvCfg):
    """The blind task plus the `perception` group, the height map around the base."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_perception(self, self.perception_body)


@configclass
class BenchRoughRmaAdaptEnvCfg(BenchRoughPrivilegedEnvCfg):
    """Phase 2 and evaluation: also `history`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_history(self.observations)


@configclass
class BenchRoughRandFrictionRmaAdaptEnvCfg(
    BenchRoughRmaAdaptEnvCfg, BenchRoughRandFrictionPrivilegedEnvCfg
):
    """Phase 2 and evaluation with the friction in `env_factors`."""


@configclass
class BenchPPORunnerCfg(AnymalDRoughPPORunnerCfg):
    max_iterations = 1500


@configclass
class BenchFlatPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_bench_flat"


@configclass
class ArenaPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_arena"


@configclass
class BenchFlatSymPPORunnerCfg(BenchFlatPPORunnerCfg):
    experiment_name = "anymal_d_bench_flat_sym"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        use_symmetry(self, anymal.compute_symmetric_states)


@configclass
class BenchRoughPPORunnerCfg(BenchPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough"


@configclass
class BenchRoughSymPPORunnerCfg(BenchRoughPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough_sym"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        use_symmetry(self, anymal.compute_symmetric_states)


@configclass
class BenchRoughPrivilegedPPORunnerCfg(BenchRoughPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough_privileged"
    obs_groups = PRIVILEGED_OBS_GROUPS


@configclass
class BenchRoughRandFrictionPrivilegedPPORunnerCfg(BenchRoughPrivilegedPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough_rand_friction_privileged"


@configclass
class BenchRoughRandFrictionBlindPPORunnerCfg(BenchRoughPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough_rand_friction"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}


@configclass
class BenchRoughRandFrictionSymPPORunnerCfg(BenchRoughSymPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough_rand_friction_sym"


@configclass
class BenchRoughPerceptivePPORunnerCfg(BenchRoughPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough_perceptive"
    obs_groups = PERCEPTIVE_OBS_GROUPS

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        use_symmetry(self, anymal_symmetric_states)


@configclass
class BenchRoughRmaPPORunnerCfg(BenchRoughPPORunnerCfg):
    """Phase 1: the benchmark PPO, privileged critic included, with the extrinsics as a further actor input."""

    experiment_name = "anymal_d_bench_rough_rma"
    obs_groups = RMA_OBS_GROUPS
    actor = RMA_ACTOR


@configclass
class BenchRoughRmaAdaptRunnerCfg(RmaAdaptRunnerCfg):
    experiment_name = "anymal_d_bench_rough_rma_adapt"


@configclass
class BenchRoughRandFrictionRmaPPORunnerCfg(BenchRoughRmaPPORunnerCfg):
    experiment_name = "anymal_d_bench_rough_rand_friction_rma"


@configclass
class BenchRoughRandFrictionRmaAdaptRunnerCfg(BenchRoughRmaAdaptRunnerCfg):
    experiment_name = "anymal_d_bench_rough_rand_friction_rma_adapt"
