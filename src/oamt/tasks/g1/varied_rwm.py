"""RWM-U for the G1 on the Mixed ground and on its flat tiles alone (Flat-Varied), and its adaptation in the arena."""

from isaaclab.utils import configclass

from oamt.tasks.g1.bench import (
    G1BenchFlatVariedEnvCfg,
    G1BenchMixedEnvCfg,
    G1BenchMixedPPORunnerCfg,
)
from oamt.tasks.g1.rwm import G1FlatWorldModelRunnerCfg, joint_values

# Normalizers of the world-model state, in STATE_MEAN's layout, from 128k steps of a blind Mixed policy on varied flat
# ground, rounded and widened: that policy crouches (hip pitch -1.5 rad, knees 1.5 rad), which another may not. No
# reward reads the finger efforts, most of which can sit at their 300 N m limit on PhysX and at 25-40 N m on Newton,
# where the arena runs: their std makes both small.
VARIED_STATE_MEAN = (
    [0.5, 0.0, 0.05]
    + [0.0, 0.0, 0.0]
    + [0.15, 0.0, -0.97]
    + joint_values(
        0.0, {".*_hip_pitch_joint": -1.0, ".*_knee_joint": 1.0, ".*_ankle_pitch_joint": -0.15}
    )
    + [0.0] * 37
    + joint_values(
        0.0,
        {
            "left_hip_yaw_joint": -10.0,
            "right_hip_yaw_joint": 10.0,
            ".*_knee_joint": -25.0,
            ".*_ankle_pitch_joint": -5.0,
        },
    )
    + [0.6, 0.6]
)
VARIED_STATE_STD = (
    [0.3, 0.3, 0.2]
    + [0.4, 0.3, 0.4]
    + [0.1, 0.06, 0.04]
    + joint_values(
        0.1,
        {
            ".*_(hip_pitch|knee)_joint": 0.4,
            ".*_ankle_(pitch|roll)_joint": 0.15,
            ".*_(five|three|one)_joint": 0.2,
        },
    )
    + joint_values(
        1.0,
        {
            ".*_hip_pitch_joint": 2.0,
            ".*_hip_(roll|yaw)_joint": 0.6,
            ".*_knee_joint": 3.5,
            ".*_ankle_pitch_joint": 2.5,
            ".*_ankle_roll_joint": 1.5,
            ".*_(shoulder_yaw|elbow_pitch|elbow_roll)_joint": 0.7,
        },
    )
    + joint_values(
        1.0,
        {
            ".*_hip_pitch_joint": 20.0,
            ".*_hip_(roll|yaw)_joint": 12.0,
            ".*_knee_joint": 30.0,
            ".*_ankle_pitch_joint": 8.0,
            ".*_ankle_roll_joint": 5.0,
            "torso_joint": 12.0,
            ".*_shoulder_pitch_joint": 7.0,
            ".*_shoulder_roll_joint": 4.0,
            ".*_shoulder_yaw_joint": 1.5,
            ".*_elbow_pitch_joint": 3.0,
            ".*_five_joint": 10.0,
            ".*_(six|four|three|one)_joint": 300.0,
        },
    )
    + [0.8, 0.8]
)
# No reward limits the finger actions either: a policy drives them to 20-190, far past the joints' limits, where
# every other action stays within 8.
VARIED_ACTION_STD = joint_values(1.0, {".*_(six|four|one)_joint": 50.0, ".*_three_joint": 10.0})


@configclass
class G1BenchFlatVariedRwmEnvCfg(G1BenchFlatVariedEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        # the world model learns from the observations before a reset (MBPOPPO.process_env_step)
        self.compute_final_obs = True


@configclass
class G1BenchMixedRwmEnvCfg(G1BenchMixedEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.compute_final_obs = True  # as on Flat-Varied


@configclass
class G1BenchFlatVariedRwmURunnerCfg(G1FlatWorldModelRunnerCfg):
    """Phase 1: the benchmark's PPO with an ensemble of five world models fitted alongside."""

    experiment_name = "g1_bench_flat_varied_rwm_u"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        ppo = G1BenchMixedPPORunnerCfg()
        self.actor, self.critic = ppo.actor, ppo.critic
        self.max_iterations = 3000  # of the benchmark's 5000: there is no rough terrain to learn
        world_model = self.algorithm.world_model_cfg
        world_model.model.state_mean = list(VARIED_STATE_MEAN)
        world_model.model.state_std = list(VARIED_STATE_STD)
        world_model.model.action_std = list(VARIED_ACTION_STD)
        world_model.model.ensemble_size = 5
        world_model.batch_size = 2000  # windows per member, as the ANYmal-D's


@configclass
class G1BenchMixedRwmURunnerCfg(G1BenchFlatVariedRwmURunnerCfg):
    """On Mixed.

    With `--checkpoint <Mixed PPO>` and `agent.algorithm.load_world_model=False`, it goes on from that policy and fits
    a new world model to it, in fewer iterations.
    """

    experiment_name = "g1_bench_mixed_rwm_u"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_iterations = G1BenchMixedPPORunnerCfg().max_iterations


@configclass
class G1ArenaAdaptRunnerCfg(G1BenchFlatVariedRwmURunnerCfg):
    """The ANYmal-D's `ArenaAdaptRunnerCfg` for the G1, `--checkpoint <Mixed or Flat-Varied RWM-U phase 1>`."""

    experiment_name = "g1_arena_adapt"
    run_name = "adapt"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_iterations = 500
        self.algorithm.num_imagined_envs = 8192
        self.algorithm.horizon = 24
        self.algorithm.max_imagined_episode_length = 64
        self.algorithm.uncertainty_penalty_weight = -0.005
        self.algorithm.anchor_weight = 0.5
        # the Mixed policy's noise, up to 1.2 rad on arms and fingers, topples it on foam and blurs the world model;
        # an entropy bonus would triple the hips' noise again within the 500 iterations
        self.algorithm.load_noise_scale = 0.3
        self.algorithm.entropy_coef = 0.0
