"""The flat G1 RWM tasks: plain PPO, phase 1, phase 2 and RWM-U offline (as for ANYmal-D).

Isaac Lab's G1 flat task as it is, on its default backend (Newton MuJoCo-Warp), as upstream trains it.
Upstream: robotic_world_model `tasks/velocity/config/g1/` (1a603a1).
"""

from dataclasses import MISSING

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.string import resolve_matching_names_values
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg as IsaacLabG1FlatEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg,
    RoughPhysicsCfg,
)

from oamt.grounds.soil import Foot
from oamt.rwm.cfg import (
    RslRlMbpoPpoAlgorithmCfg,
    RslRlMbpoPpoRunnerCfg,
    RslRlRecurrentDynamicsCfg,
    RslRlRecurrentWorldModelCfg,
    VelocityTrackingTaskCfg,
)
from oamt.tasks import mdp as oamt_mdp

FEET = ".*_ankle_roll_link"
# the collision box under each ankle roll link of `g1_minimal.usd`: 0.203 x 0.065 m, its bottom 3.4 cm below the link
FOOT = Foot(FEET, half_size=(0.1016, 0.0327), offset=(0.0359, 0.0, -0.0344))


def stable_hands_on_newton(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    """Four MuJoCo-Warp substeps (1.25 ms): at Isaac Lab's two, MuJoCo-Warp 4.1 lets the hands' fingers diverge.

    Their PD (kd 10 on 14 g links) held at 2.5 ms on MuJoCo-Warp 3.12; on 4.1 finger speeds reach thousands of rad/s
    within a second of walking and the G1 falls.
    """
    physics = cfg.sim.physics
    assert isinstance(physics, RoughPhysicsCfg)
    physics.newton_mjwarp.num_substeps = 4


@configclass
class G1FlatEnvCfg(IsaacLabG1FlatEnvCfg):
    foot: Foot = FOOT

    def __post_init__(self) -> None:
        super().__post_init__()
        # one joint and body order, the state layout below, under every backend
        self.scene.robot.joint_ordering = "physx"
        self.scene.robot.body_ordering = "physx"
        stable_hands_on_newton(self)


@configclass
class ObservationsCfgRwm(ObservationsCfg):
    """The policy observations plus the world model's state (with the feet speed of `feet_slide`), goal, labels."""

    @configclass
    class StateCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        joint_effort = ObsTerm(func=mdp.joint_effort)
        feet_speed = ObsTerm(
            func=oamt_mdp.body_planar_speed,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)},
        )

    @configclass
    class GoalCfg(ObsGroup):
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )

    @configclass
    class LabelsCfg(ObsGroup):
        """The feet contacts, then the torso contact that ends the episode."""

        feet_contacts = ObsTerm(
            func=oamt_mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
                "threshold": 1.0,
            },
        )
        base_contact = ObsTerm(
            func=oamt_mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"),
                "threshold": 1.0,
            },
        )

    state: StateCfg = StateCfg()
    goal: GoalCfg = GoalCfg()
    labels: LabelsCfg = LabelsCfg()


@configclass
class G1FlatWorldModelEnvCfg(G1FlatEnvCfg):
    observations: ObservationsCfgRwm = ObservationsCfgRwm()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations.policy.height_scan = None  # flat: the scene has no height scanner
        # the world model learns from the observations before a reset (MBPOPPO.process_env_step)
        self.compute_final_obs = True


@configclass
class G1FlatImaginationEnvCfg(G1FlatWorldModelEnvCfg):
    """The single real env that grounds policy optimization in imagination."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 1


# Joints in the order of the state (the PhysX order).
JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "torso_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_elbow_roll_joint",
    "right_elbow_roll_joint",
    "left_five_joint",
    "left_three_joint",
    "left_zero_joint",
    "right_five_joint",
    "right_three_joint",
    "right_zero_joint",
    "left_six_joint",
    "left_four_joint",
    "left_one_joint",
    "right_six_joint",
    "right_four_joint",
    "right_one_joint",
    "left_two_joint",
    "right_two_joint",
]

# Soft position limits [rad] of the joints with a limit reward, relative to their default positions.
SOFT_JOINT_POS_LIMITS = {
    ".*_ankle_pitch_joint": (-0.38, 0.89),
    ".*_ankle_roll_joint": (-0.24, 0.24),
}


def _joint_values(default: float, values: dict[str, float]) -> list[float]:
    """One value per joint: that of the first name expression matching it, else the default."""
    result = [default] * len(JOINT_NAMES)
    for index, _, value in zip(*resolve_matching_names_values(values, JOINT_NAMES), strict=True):
        result[index] = value
    return result


# Normalizers of the world-model state, rounded by upstream from a rollout of a trained policy: base lin vel [m/s],
# base ang vel [rad/s], projected gravity, joint pos [rad], joint vel [rad/s], joint efforts [N m], feet speeds [m/s].
STATE_MEAN = (
    [0.5, 0.0, 0.0]
    + [0.0, 0.0, 0.0]
    + [0.0, 0.0, -1.0]
    + _joint_values(
        0.0, {".*_hip_pitch_joint": -0.25, ".*_knee_joint": 0.5, ".*_ankle_pitch_joint": -0.15}
    )
    + [0.0] * 37
    + _joint_values(
        0.0,
        {
            "left_hip_roll_joint": 8.0,
            "right_hip_roll_joint": -8.0,
            "left_hip_yaw_joint": -8.0,
            "right_hip_yaw_joint": 8.0,
            ".*_knee_joint": -20.0,
            "left_six_joint": 25.0,
            "right_six_joint": -25.0,
            "left_four_joint": 40.0,
            "right_four_joint": -40.0,
        },
    )
    + [0.6, 0.6]
)
STATE_STD = (
    [0.3, 0.3, 0.1]
    + [0.3, 0.15, 0.2]
    + [0.03, 0.06, 0.04]
    + _joint_values(0.05, {".*_hip_(pitch|roll)_joint": 0.1, ".*_knee_joint": 0.15})
    + _joint_values(
        1.0,
        {
            ".*_hip_pitch_joint": 1.5,
            ".*_hip_(roll|yaw)_joint": 0.5,
            ".*_knee_joint": 3.5,
            ".*_ankle_pitch_joint": 2.5,
            ".*_ankle_roll_joint": 1.5,
            ".*_(shoulder_yaw|elbow_pitch|elbow_roll)_joint": 0.5,
        },
    )
    + _joint_values(
        1.0,
        {
            ".*_hip_pitch_joint": 15.0,
            ".*_hip_(roll|yaw)_joint": 12.0,
            ".*_knee_joint": 25.0,
            ".*_ankle_pitch_joint": 7.0,
            ".*_ankle_roll_joint": 5.0,
            "torso_joint": 12.0,
            ".*_shoulder_pitch_joint": 7.0,
            ".*_shoulder_roll_joint": 4.0,
            ".*_shoulder_yaw_joint": 1.5,
            ".*_elbow_pitch_joint": 3.0,
            ".*_six_joint": 15.0,
            ".*_four_joint": 25.0,
        },
    )
    + [0.8, 0.8]
)


@configclass
class G1FlatWorldModelRunnerCfg(RslRlMbpoPpoRunnerCfg):
    """Phase 1: PPO on simulator rollouts, with the world model fitted to their experience."""

    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 50
    experiment_name = "g1_flat"
    run_name = "world_model"
    obs_groups = {
        "actor": ["policy"],
        "critic": ["policy"],
        "state": ["state"],
        "goal": ["goal"],
        "labels": ["labels"],
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128], activation="elu", obs_normalization=False
    )
    algorithm = RslRlMbpoPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        task_cfg=VelocityTrackingTaskCfg(
            num_feet=2,
            num_undesired_contacts=0,
            joint_names=JOINT_NAMES,
            soft_joint_pos_limits=SOFT_JOINT_POS_LIMITS,
        ),
        world_model_cfg=RslRlRecurrentDynamicsCfg(
            model=RslRlRecurrentWorldModelCfg(state_mean=STATE_MEAN, state_std=STATE_STD),
            history_length=32,
            window_length=8,
            label_lookahead=1,
            num_updates=20,
            batch_size=5000,
            loss_weights={"state": 1.0, "bound": 1.0, "label": 10.0},
            state_bound_margin=5.0,
            replay_buffer_capacity=1000 * 4096,
        ),
    )


@configclass
class G1FlatImaginationRunnerCfg(G1FlatWorldModelRunnerCfg):
    """Phase 2: PPO mostly on imagined rollouts, the world model still fitted to the real env.

    The checkpoint given to the run provides the world model; the policy starts from scratch unless `load_policy`.
    """

    run_name = "imagination"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        self.algorithm.num_imagined_envs = 8192
        self.algorithm.horizon = 24
        self.algorithm.max_imagined_episode_length = 256
        self.algorithm.load_policy = False
        # upstream: with phase 1's action noise and entropy bonus, the noise of a humanoid that cannot walk yet
        # grows until the simulation diverges
        self.actor.distribution_cfg.init_std = 0.2
        self.algorithm.entropy_coef = 0.002


@configclass
class G1FlatOfflineRunnerCfg(G1FlatImaginationRunnerCfg):
    """RWM-U offline: phase 2 on a recorded dataset with a fixed ensemble of five, without a simulator.

    Imagined rollouts start from the dataset's states, and their rewards are penalized with the ensemble's
    disagreement. `oamt-rwm offline` sets the dataset and the ensemble.
    """

    max_iterations = 5000
    run_name = "offline"

    dataset_path: str = MISSING
    """CSV file or directory of CSV files with one recorded step per row (`oamt-rwm record`)."""

    num_dataset_envs: int = 100
    """Number of dataset segments replayed in parallel."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.obs_groups["prev_action"] = ["prev_action"]
        self.algorithm.uncertainty_penalty_weight = -0.001
        self.algorithm.use_real_rollouts = False
        self.algorithm.world_model_cfg.model.ensemble_size = 5
        self.algorithm.world_model_cfg.num_updates = 0
        self.algorithm.world_model_cfg.replay_buffer_capacity = 10000
        # upstream: phase 1's action noise and entropy bonus, and the default limit on the imagined states
        self.actor.distribution_cfg.init_std = 1.0
        self.algorithm.entropy_coef = 0.008
        self.algorithm.world_model_cfg.state_bound_margin = 0.5
        # upstream: one command per imagined episode, which reduces the falls of the resulting policy
        assert isinstance(self.algorithm.task_cfg, VelocityTrackingTaskCfg)
        self.algorithm.task_cfg.command_resampling_time_range = (5.0, 6.0)
