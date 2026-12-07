"""The flat ANYmal-D RWM tasks: plain PPO, phase 1, phase 2 and RWM-U offline.

Phase 1 is PPO with the world model fitted alongside, phase 2 PPO in imagination, and RWM-U offline phase 2 on a
recorded dataset.

Upstream: robotic_world_model `tasks/velocity/config/anymal_d/` (1a603a1).
"""

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg
from isaaclab_tasks.core.velocity.config.anymal_d.flat_env_cfg import (
    AnymalDFlatEnvCfg as IsaacLabAnymalDFlatEnvCfg,
)
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

from oamt.rwm.cfg import (
    RslRlMbpoPpoAlgorithmCfg,
    RslRlMbpoPpoRunnerCfg,
    RslRlRecurrentDynamicsCfg,
    RslRlRecurrentWorldModelCfg,
    VelocityTrackingTaskCfg,
)
from oamt.tasks.anymal_d.common import ObservationsCfgRwm, RewardsCfgTrain, pin_joint_order


@configclass
class AnymalDFlatEnvCfg(IsaacLabAnymalDFlatEnvCfg):
    rewards: RewardsCfgTrain = RewardsCfgTrain()

    def __post_init__(self) -> None:
        super().__post_init__()
        physics = self.sim.physics
        assert isinstance(physics, RoughPhysicsCfg)
        # Isaac Lab's flat cfg picks Newton; the project trains on PhysX
        physics.default = physics.ovphysx
        pin_joint_order(self)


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


@configclass
class AnymalDFlatWorldModelRunnerCfg(RslRlMbpoPpoRunnerCfg):
    """Phase 1: PPO on simulator rollouts, with the world model fitted to their experience."""

    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 50
    experiment_name = "anymal_d_flat"
    run_name = "world_model"
    obs_groups = {
        "actor": ["policy"],
        "critic": ["policy"],
        "state": ["state"],
        "goal": ["goal"],
        "labels": ["labels"],
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128], activation="elu", obs_normalization=False
    )
    algorithm = RslRlMbpoPpoAlgorithmCfg(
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


@configclass
class AnymalDFlatImaginationRunnerCfg(AnymalDFlatWorldModelRunnerCfg):
    """Phase 2: PPO mostly on imagined rollouts, the world model still fitted to the few real envs.

    The checkpoint given to the run provides the world model; the policy starts from scratch unless `load_policy`.
    """

    run_name = "imagination"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        self.algorithm.num_imagined_envs = 8192
        self.algorithm.horizon = 24
        self.algorithm.max_imagined_episode_length = 64
        self.algorithm.load_policy = False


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
