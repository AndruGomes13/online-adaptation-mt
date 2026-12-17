"""The ANYmal-D RWM tasks: flat (plain PPO, phase 1, phase 2, RWM-U offline) and on the rough benchmark terrain.

Phase 1 is PPO with the world model fitted alongside, phase 2 PPO in imagination, and RWM-U offline phase 2 on a
recorded dataset. On rough ground, RWM and RWM-U (an ensemble whose disagreement penalizes phase 2) both run online.

Upstream: robotic_world_model `tasks/velocity/config/anymal_d/` (1a603a1).
"""

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg
from isaaclab_tasks.core.velocity.config.anymal_d.flat_env_cfg import (
    AnymalDFlatEnvCfg as IsaacLabAnymalDFlatEnvCfg,
)
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

from oamt.grounds.soil import Foot
from oamt.rwm.cfg import (
    RslRlMbpoPpoAlgorithmCfg,
    RslRlMbpoPpoRunnerCfg,
    RslRlRecurrentDynamicsCfg,
    RslRlRecurrentWorldModelCfg,
    VelocityTrackingTaskCfg,
)
from oamt.tasks.anymal_d.bench import (
    BenchRoughEnvCfg,
    BenchRoughPPORunnerCfg,
    BenchRoughPrivilegedEnvCfg,
    BenchRoughRandFrictionPrivilegedEnvCfg,
)
from oamt.tasks.anymal_d.common import (
    FOOT,
    ObservationsCfgRwm,
    RewardsCfgTrain,
    full_colliders,
    pin_joint_order,
)
from oamt.tasks.rma import PRIVILEGED_OBS_GROUPS


@configclass
class AnymalDFlatEnvCfg(IsaacLabAnymalDFlatEnvCfg):
    rewards: RewardsCfgTrain = RewardsCfgTrain()
    foot: Foot = FOOT

    def __post_init__(self) -> None:
        super().__post_init__()
        physics = self.sim.physics
        assert isinstance(physics, RoughPhysicsCfg)
        # Isaac Lab's flat cfg picks Newton; the project trains on PhysX
        physics.default = physics.ovphysx
        pin_joint_order(self)
        full_colliders(self)


@configclass
class AnymalDFlatWorldModelEnvCfg(AnymalDFlatEnvCfg):
    observations: ObservationsCfgRwm = ObservationsCfgRwm()

    def __post_init__(self) -> None:
        super().__post_init__()
        # the world model learns from the observations before a reset (MBPOPPO.process_env_step)
        self.compute_final_obs = True


@configclass
class AnymalDFlatImaginationEnvCfg(AnymalDFlatWorldModelEnvCfg):
    """The few real envs that ground policy optimization in imagination."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 10


# Normalizers of the world-model state: base lin vel [m/s], base ang vel [rad/s], projected gravity, joint pos [rad],
# joint vel [rad/s], joint efforts [N m], joints in `common.JOINT_NAMES` order (LF, LH, RF, RH for HAA, HFE, KFE).
STATE_MEAN = (
    [0.0] * 8
    + [-1.0]
    + [0.0] * 24
    + [-2.0, -2.0, 2.0, 2.0, -6.0, 8.0, -6.0, 8.0, 12.0, -12.0, 12.0, -12.0]
)
STATE_STD = (
    [0.5, 0.5, 0.1, 0.3, 0.3, 0.5, 0.02, 0.02, 0.04]
    + [0.15] * 12
    + [1.0] * 4
    + [1.5] * 4
    + [2.5] * 4
    + [15.0] * 12
)


RWM_OBS_GROUPS = {
    "actor": ["policy"],
    "critic": ["policy"],
    "state": ["state"],
    "goal": ["goal"],
    "labels": ["labels"],
}
WORLD_MODEL_ALGORITHM = RslRlMbpoPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.005,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
    task_cfg=VelocityTrackingTaskCfg(),
    world_model_cfg=RslRlRecurrentDynamicsCfg(
        model=RslRlRecurrentWorldModelCfg(state_mean=STATE_MEAN, state_std=STATE_STD),
        history_length=32,
        window_length=8,
        label_lookahead=64,
        num_updates=20,
        batch_size=5000,
        replay_buffer_capacity=1000 * 4096,
    ),
)


def _imagine(algorithm: RslRlMbpoPpoAlgorithmCfg) -> None:
    """The phase-2 settings; the policy starts from scratch."""
    algorithm.num_imagined_envs = 8192
    algorithm.horizon = 24
    algorithm.max_imagined_episode_length = 64
    algorithm.load_policy = False


def _ensemble(algorithm: RslRlMbpoPpoAlgorithmCfg) -> None:
    """RWM-U: five members, whose disagreement measures the epistemic uncertainty."""
    algorithm.world_model_cfg.model.ensemble_size = 5
    algorithm.world_model_cfg.batch_size = 2000  # windows per member; 5000 runs out of 32 GB


@configclass
class AnymalDFlatWorldModelRunnerCfg(RslRlMbpoPpoRunnerCfg):
    """Phase 1: PPO on simulator rollouts, with the world model fitted to their experience."""

    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 50
    experiment_name = "anymal_d_flat"
    run_name = "world_model"
    obs_groups = RWM_OBS_GROUPS
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128], activation="elu", obs_normalization=False
    )
    algorithm = WORLD_MODEL_ALGORITHM


@configclass
class AnymalDFlatImaginationRunnerCfg(AnymalDFlatWorldModelRunnerCfg):
    """Phase 2: PPO mostly on imagined rollouts, the world model still fitted to the few real envs.

    The checkpoint given to the run provides the world model; the policy starts from scratch unless `load_policy`.
    """

    run_name = "imagination"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        _imagine(self.algorithm)


@configclass
class AnymalDFlatOfflineRunnerCfg(AnymalDFlatImaginationRunnerCfg):
    """RWM-U offline: phase 2 on a recorded dataset with a fixed ensemble of five, without a simulator.

    Imagined rollouts start from the dataset's states, and their rewards are penalized with the ensemble's
    disagreement. `oamt-rwm offline` sets the dataset and the ensemble.
    """

    max_iterations = 8000
    run_name = "offline"

    dataset_path: str = MISSING
    """CSV file or directory of CSV files with one recorded step per row (`oamt-rwm record`)."""

    num_dataset_envs: int = 100
    """Number of dataset segments replayed in parallel."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.obs_groups["prev_action"] = ["prev_action"]
        self.algorithm.uncertainty_penalty_weight = -0.02
        self.algorithm.use_real_rollouts = False
        self.algorithm.world_model_cfg.model.ensemble_size = 5
        self.algorithm.world_model_cfg.num_updates = 0
        self.algorithm.world_model_cfg.replay_buffer_capacity = 10000
        # the dataset covers a narrower range of states than a run with a simulator
        self.algorithm.world_model_cfg.state_bound_margin = 5.0
        # upstream: with the 64-step imagined episodes of phase 2 the policy falls more often
        self.algorithm.max_imagined_episode_length = 256


@configclass
class BenchRoughRwmEnvCfg(BenchRoughEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        # the world model learns from the observations before a reset (MBPOPPO.process_env_step)
        self.compute_final_obs = True


@configclass
class BenchRoughPrivilegedRwmEnvCfg(BenchRoughRwmEnvCfg, BenchRoughPrivilegedEnvCfg):
    """Phase 1, with what its critic reads."""


@configclass
class BenchRoughRandFrictionPrivilegedRwmEnvCfg(
    BenchRoughRwmEnvCfg, BenchRoughRandFrictionPrivilegedEnvCfg
):
    """The same with one friction per robot."""


@configclass
class BenchRoughRwmImaginationEnvCfg(BenchRoughRwmEnvCfg):
    """One real env per terrain column: Isaac Lab puts env i in column floor(i / (num_envs / num_cols))."""

    def __post_init__(self) -> None:
        super().__post_init__()
        generator = self.scene.terrain.terrain_generator
        assert generator is not None
        self.scene.num_envs = generator.num_cols


# The std of 128k recorded steps of the rough PPO policy (`Oamt-Bench-Rough-AnymalD`), rounded; same layout as
# STATE_STD. The terrain widens the projected gravity 2-7x, joint positions 2-3x, roll and pitch rates 2x, joint
# velocities 1.2-1.9x and efforts 1.7x, and narrows the yaw rate (0.5 -> 0.35); the means stay STATE_MEAN's
# (offsets < 0.4 std).
ROUGH_STATE_STD = (
    [0.45, 0.5, 0.13, 0.7, 0.6, 0.35, 0.12, 0.13, 0.07]
    + [0.35] * 4
    + [0.5] * 4
    + [0.45] * 4
    + [1.9] * 4
    + [2.3] * 4
    + [2.9] * 4
    + [25.0] * 12
)


@configclass
class BenchRoughRwmRunnerCfg(BenchRoughPPORunnerCfg):
    """Phase 1 on rough ground: the benchmark PPO with the world model fitted alongside."""

    experiment_name = "anymal_d_bench_rough_rwm"
    run_name = "world_model"
    obs_groups = {**RWM_OBS_GROUPS, **PRIVILEGED_OBS_GROUPS}
    algorithm: RslRlMbpoPpoAlgorithmCfg = WORLD_MODEL_ALGORITHM

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        self.algorithm.world_model_cfg.model.state_std = list(ROUGH_STATE_STD)


@configclass
class BenchRoughRwmImaginationRunnerCfg(BenchRoughRwmRunnerCfg):
    """Phase 2 on rough ground, `--checkpoint <phase-1 model.pt>`; the policy starts from scratch.

    The critic is blind: the world model predicts no terrain.
    """

    run_name = "imagination"
    obs_groups = RWM_OBS_GROUPS

    def __post_init__(self) -> None:
        super().__post_init__()
        _imagine(self.algorithm)


@configclass
class BenchRoughRwmURunnerCfg(BenchRoughRwmRunnerCfg):
    experiment_name = "anymal_d_bench_rough_rwm_u"

    def __post_init__(self) -> None:
        super().__post_init__()
        _ensemble(self.algorithm)


@configclass
class BenchRoughRandFrictionRwmURunnerCfg(BenchRoughRwmURunnerCfg):
    experiment_name = "anymal_d_bench_rough_rand_friction_rwm_u"


@configclass
class ArenaRwmURunnerCfg(BenchRoughRwmURunnerCfg):
    """In the arena, which has no privileged observations."""

    obs_groups = RWM_OBS_GROUPS


@configclass
class BenchRoughRwmUImaginationRunnerCfg(BenchRoughRwmImaginationRunnerCfg):
    """Phase 2 of RWM-U: imagined rewards penalized with the ensemble's disagreement (README's online weight)."""

    experiment_name = "anymal_d_bench_rough_rwm_u"

    def __post_init__(self) -> None:
        super().__post_init__()
        _ensemble(self.algorithm)
        self.algorithm.uncertainty_penalty_weight = -0.02


@configclass
class ArenaAdaptRunnerCfg(BenchRoughRwmUImaginationRunnerCfg):
    """Adaptation to one arena ground, `--checkpoint <rough RWM-U phase 1>`: its policy and world model go on learning.

    The world model is fitted to the arena's real steps; the policy is updated on them and on rollouts imagined from
    them, penalized with the ensemble's disagreement, and held near the policy it starts from: without that pull,
    the ice policy settles on standing. Its real-step budget is the env count x 24 x the iterations.
    """

    experiment_name = "anymal_d_arena_adapt"
    run_name = "adapt"
    max_iterations = 500

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.load_policy = True
        self.algorithm.load_critic = False  # phase 1's reads privileged observations
        self.algorithm.uncertainty_penalty_weight = -0.005
        self.algorithm.anchor_weight = 0.5
