"""Isaac Lab's G1 rough task, blind and on PhysX, also with randomized friction, plus RMA.

Isaac Lab's G1 randomizes no CoM, so the env factors' CoM offset is 0.
"""

from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg
from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg

from oamt.grounds.soil import Foot
from oamt.tasks.bench import blind_on_physx, randomize_friction
from oamt.tasks.g1.rwm import FOOT, ObservationsCfgRwm, stable_hands_on_newton
from oamt.tasks.perception import PERCEPTIVE_OBS_GROUPS, add_perception, g1_symmetric_states
from oamt.tasks.rma import (
    PRIVILEGED_OBS_GROUPS,
    RMA_ACTOR,
    RMA_OBS_GROUPS,
    RmaAdaptRunnerCfg,
    add_history,
    add_privileged,
)
from oamt.tasks.symmetry import compute_symmetric_states, use_symmetry

BASE = "torso_link"


@configclass
class G1BenchRoughEnvCfg(G1RoughEnvCfg):
    observations: ObservationsCfgRwm = ObservationsCfgRwm()
    foot: Foot = FOOT
    perception_body: str = BASE  # the height map's centre (`oamt.tasks.perception`)

    def __post_init__(self) -> None:
        super().__post_init__()
        blind_on_physx(self)
        # the same joint and body order on PhysX and Newton
        self.scene.robot.joint_ordering = "physx"
        self.scene.robot.body_ordering = "physx"
        stable_hands_on_newton(self)


@configclass
class G1BenchRoughRandFrictionEnvCfg(G1BenchRoughEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        randomize_friction(self)


@configclass
class G1BenchRoughPrivilegedEnvCfg(G1BenchRoughEnvCfg):
    """`env_factors` and the scan, which the critic and RMA's encoder read."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_privileged(self, self.perception_body)


@configclass
class G1BenchRoughRandFrictionPrivilegedEnvCfg(
    G1BenchRoughPrivilegedEnvCfg, G1BenchRoughRandFrictionEnvCfg
):
    """The same with the friction in `env_factors`."""


@configclass
class G1BenchRoughPerceptiveEnvCfg(G1BenchRoughEnvCfg):
    """The blind task plus the `perception` group, the height map around the torso."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_perception(self, self.perception_body)


@configclass
class G1BenchRoughRmaAdaptEnvCfg(G1BenchRoughPrivilegedEnvCfg):
    """Phase 2 and evaluation: also `history`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_history(self.observations)


@configclass
class G1BenchRoughRandFrictionRmaAdaptEnvCfg(
    G1BenchRoughRmaAdaptEnvCfg, G1BenchRoughRandFrictionPrivilegedEnvCfg
):
    """Phase 2 and evaluation with the friction in `env_factors`."""


@configclass
class G1BenchRoughPPORunnerCfg(G1RoughPPORunnerCfg):
    experiment_name = "g1_bench_rough"

    def __post_init__(self) -> None:
        name = self.experiment_name
        super().__post_init__()  # sets its own name
        self.experiment_name = name


@configclass
class G1BenchRoughSymPPORunnerCfg(G1BenchRoughPPORunnerCfg):
    experiment_name = "g1_bench_rough_sym"

    def __post_init__(self) -> None:
        super().__post_init__()
        use_symmetry(self, compute_symmetric_states)


@configclass
class G1BenchRoughPrivilegedPPORunnerCfg(G1BenchRoughPPORunnerCfg):
    experiment_name = "g1_bench_rough_privileged"
    obs_groups = PRIVILEGED_OBS_GROUPS


@configclass
class G1BenchRoughRandFrictionPrivilegedPPORunnerCfg(G1BenchRoughPrivilegedPPORunnerCfg):
    experiment_name = "g1_bench_rough_rand_friction_privileged"


@configclass
class G1BenchRoughRandFrictionSymPPORunnerCfg(G1BenchRoughSymPPORunnerCfg):
    experiment_name = "g1_bench_rough_rand_friction_sym"


@configclass
class G1BenchRoughPerceptivePPORunnerCfg(G1BenchRoughPPORunnerCfg):
    experiment_name = "g1_bench_rough_perceptive"
    obs_groups = PERCEPTIVE_OBS_GROUPS

    def __post_init__(self) -> None:
        super().__post_init__()
        use_symmetry(self, g1_symmetric_states)


@configclass
class G1BenchRoughRmaPPORunnerCfg(G1BenchRoughPPORunnerCfg):
    """Phase 1: the benchmark PPO, privileged critic included, with the extrinsics as a further actor input."""

    experiment_name = "g1_bench_rough_rma"
    obs_groups = RMA_OBS_GROUPS
    actor = RMA_ACTOR


@configclass
class G1BenchRoughRmaAdaptRunnerCfg(RmaAdaptRunnerCfg):
    experiment_name = "g1_bench_rough_rma_adapt"


@configclass
class G1BenchRoughRandFrictionRmaPPORunnerCfg(G1BenchRoughRmaPPORunnerCfg):
    experiment_name = "g1_bench_rough_rand_friction_rma"


@configclass
class G1BenchRoughRandFrictionRmaAdaptRunnerCfg(G1BenchRoughRmaAdaptRunnerCfg):
    experiment_name = "g1_bench_rough_rand_friction_rma_adapt"
