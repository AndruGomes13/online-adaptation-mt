"""ANYmal-D tasks: the flat RWM tasks and the benchmark grounds (flat, compliant, rough, mixed).

Upstream: robotic_world_model `config/anymal_d/flat_env_cfg.py`, `agents/rsl_rl_ppo_cfg.py` (82147f9),
`config/anymal_d_bench/` and `config/anymal_d_ground/` (newton-eval, #25).
"""

from typing import cast

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
from isaaclab_rl.rsl_rl import RslRlDistillationRunnerCfg, RslRlMLPModelCfg
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg import (
    AnymalDFlatPPORunnerCfg,
    AnymalDRoughPPORunnerCfg,
)
from isaaclab_tasks.core.velocity.config.anymal_d.flat_env_cfg import (
    AnymalDFlatEnvCfg as IsaacLabAnymalDFlatEnvCfg,
)
from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    EventsCfg,
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg,
    RewardsCfg,
    RoughPhysicsCfg,
)

from oamt.rma.cfg import RslRlRmaActorCfg, RslRlRmaAdaptationAlgorithmCfg, RslRlRmaStudentCfg
from oamt.rwm.cfg import (
    RslRlMbrlImaginationCfg,
    RslRlMbrlOnPolicyRunnerCfg,
    RslRlMbrlPpoAlgorithmCfg,
    RslRlNormalizerCfg,
    RslRlSystemDynamicsCfg,
)
from oamt.tasks import mdp as oamt_mdp
from oamt.terrain.mixed import COMPLIANT_TILE, MixedTerrainImporterCfg, SunkenFlatTerrainCfg
from oamt.terrain.tiles import TileTerrainImporterCfg

# Policy I/O order of the joints and contact bodies, pinned because the backends parse the articulation
# differently (PhysX by joint type, Newton by leg) and a policy must transfer between them.
JOINT_NAMES = [
    f"{leg}_{joint}" for joint in ("HAA", "HFE", "KFE") for leg in ("LF", "LH", "RF", "RH")
]
THIGH_NAMES = [f"{leg}_THIGH" for leg in ("LF", "LH", "RF", "RH")]
FOOT_NAMES = [f"{leg}_FOOT" for leg in ("LF", "LH", "RF", "RH")]


def _joints() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=list(JOINT_NAMES), preserve_order=True)


def _contacts(body_names: list[str]) -> SceneEntityCfg:
    return SceneEntityCfg("contact_forces", body_names=list(body_names), preserve_order=True)


def pin_joint_order(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    cfg.actions.joint_pos.joint_names = list(JOINT_NAMES)
    cfg.actions.joint_pos.preserve_order = True
    for term in (cfg.observations.policy.joint_pos, cfg.observations.policy.joint_vel):
        term.params["asset_cfg"] = _joints()


@configclass
class RewardsCfgTrain(RewardsCfg):
    stand_still = RewTerm(
        func=oamt_mdp.joint_pos_stand_still,
        weight=-1.0,
        params={"command_name": "base_velocity", "threshold": 0.05},
    )


@configclass
class ObservationsCfgPretrain(ObservationsCfg):
    """The policy observations plus the dynamics model's inputs and output heads (order preserved)."""

    @configclass
    class SystemStateCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": _joints()})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": _joints()})
        joint_torque = ObsTerm(func=mdp.joint_effort, params={"asset_cfg": _joints()})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemActionCfg(ObsGroup):
        pred_actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemContactCfg(ObsGroup):
        thigh_contact = ObsTerm(
            func=oamt_mdp.body_contact,
            params={"sensor_cfg": _contacts(THIGH_NAMES), "threshold": 1.0},
        )
        foot_contact = ObsTerm(
            func=oamt_mdp.body_contact,
            params={"sensor_cfg": _contacts(FOOT_NAMES), "threshold": 1.0},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemTerminationCfg(ObsGroup):
        base_contact = ObsTerm(
            func=oamt_mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "threshold": 1.0,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    system_state: SystemStateCfg = SystemStateCfg()
    system_action: SystemActionCfg = SystemActionCfg()
    system_contact: SystemContactCfg = SystemContactCfg()
    system_termination: SystemTerminationCfg = SystemTerminationCfg()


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
class AnymalDFlatPretrainEnvCfg(AnymalDFlatEnvCfg):
    observations: ObservationsCfgPretrain = ObservationsCfgPretrain()


@configclass
class AnymalDFlatFinetuneEnvCfg(AnymalDFlatPretrainEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.commands.base_velocity.class_type = oamt_mdp.SampleUniformVelocityCommand


# Normalizers of the dynamics model state ([lin vel, ang vel, gravity, 12 joint pos, 12 joint vel, 12 torques]) and action.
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
class AnymalDFlatPPOPretrainRunnerCfg(AnymalDFlatPPORunnerCfg, RslRlMbrlOnPolicyRunnerCfg):
    # configclass resolves the stock base's default first, so the runner class is named again here
    class_name = "oamt.rwm.runners.mbpo_on_policy_runner:MBPOOnPolicyRunner"
    run_name = "pretrain"
    system_dynamics = RslRlSystemDynamicsCfg(
        ensemble_size=1,
        history_horizon=32,
        architecture_config={
            "type": "rnn",
            "rnn_type": "gru",
            "rnn_num_layers": 2,
            "rnn_hidden_size": 256,
            "state_mean_shape": [128],
            "state_logstd_shape": [128],
            "extension_shape": [128],
            "contact_shape": [128],
            "termination_shape": [128],
        },
        freeze_auxiliary=False,
    )
    imagination = RslRlMbrlImaginationCfg(
        num_envs=0,
        num_steps_per_env=0,
        max_episode_length=0,
        command_resample_interval_range=None,
        uncertainty_penalty_weight=0.0,
        state_normalizer=RslRlNormalizerCfg(mean=STATE_MEAN, std=STATE_STD),
        action_normalizer=RslRlNormalizerCfg(mean=[0.0] * 12, std=[1.0] * 12),
    )
    algorithm = RslRlMbrlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        system_dynamics_learning_rate=1.0e-3,
        system_dynamics_weight_decay=0.0,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        system_dynamics_forecast_horizon=8,
        system_dynamics_loss_weights={
            "state": 1.0,
            "sequence": 1.0,
            "bound": 1.0,
            "kl": 0.1,
            "extension": 1.0,
            "contact": 1.0,
            "termination": 1.0,
        },
        system_dynamics_num_mini_batches=20,
        system_dynamics_mini_batch_size=5000,
        system_dynamics_replay_buffer_size=1000,
        system_dynamics_num_eval_trajectories=100,
        system_dynamics_len_eval_trajectory=400,
        system_dynamics_eval_traj_noise_scale=[0.1, 0.2, 0.4, 0.5, 0.8],
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_iterations = 2000


@configclass
class AnymalDFlatPPOFinetuneRunnerCfg(AnymalDFlatPPOPretrainRunnerCfg):
    run_name = "finetune"
    load_system_dynamics = True
    system_dynamics_warmup_iterations = 500

    def __post_init__(self) -> None:
        super().__post_init__()
        self.imagination.num_envs = 8192
        self.imagination.num_steps_per_env = 24
        self.imagination.max_episode_length = 256
        self.imagination.command_resample_interval_range = [100, 120]


# Ground compliance levels [N/m]; damping scales with sqrt(k) to keep the damping ratio of the soft level.
HARD_STIFFNESS = 0.0
SOFT_STIFFNESS, SOFT_DAMPING = 5.0e3, 150.0
DR_STIFFNESS = [5.0e3, 1.0e4, 2.0e4, 5.0e4, 1.0e5, 2.0e5, 5.0e5, HARD_STIFFNESS]
DR_DAMPING = [SOFT_DAMPING * (k / SOFT_STIFFNESS) ** 0.5 if k > 0.0 else 0.0 for k in DR_STIFFNESS]


@configclass
class BenchRoughEnvCfg(AnymalDRoughEnvCfg):
    """Benchmark base: the rough task with the blind flat observation and the rough rewards."""

    observations: ObservationsCfgPretrain = ObservationsCfgPretrain()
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
    experiment_name = "anymal_d_bench_mixed"


# --- RMA on the compliant ground: phase 1 (base policy + env-factor encoder), phase 2 (adaptation module)

HISTORY_LENGTH = 50  # steps, as in the paper; 1 s at the 50 Hz control rate here


@configclass
class EnvFactorsCfg(ObsGroup):
    env_factors = ObsTerm(
        func=oamt_mdp.ground_and_body_factors,
        params={
            "foot_body_names": list(FOOT_NAMES),
            "base_body_name": "base",
            "include_body": True,
        },
    )

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfgRma(ObservationsCfgPretrain):
    env_factors: EnvFactorsCfg = EnvFactorsCfg()
    history: ObsGroup | None = None


@configclass
class BenchCompliantRmaEnvCfg(BenchCompliantEnvCfg):
    """Phase 1: the DR task plus the privileged `env_factors` group."""

    observations: ObservationsCfgRma = ObservationsCfgRma()


@configclass
class BenchCompliantRmaAdaptEnvCfg(BenchCompliantRmaEnvCfg):
    """Phase 2 and evaluation: also `history`, the last policy observations without the command, oldest first."""

    def __post_init__(self) -> None:
        super().__post_init__()
        history = replace(self.observations.policy)
        history.velocity_commands = None
        history.history_length = HISTORY_LENGTH
        history.flatten_history_dim = False  # (num_envs, time, features) for the 1-D CNN
        self.observations.history = history


RMA_OBS_GROUPS = {
    "actor": ["policy"],
    "critic": ["policy", "env_factors"],
    "env_factors": ["env_factors"],
}
RMA_ACTOR = RslRlRmaActorCfg(
    hidden_dims=[512, 256, 128],
    activation="elu",
    obs_normalization=False,
    distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
)


@configclass
class BenchCompliantRmaPPORunnerCfg(BenchCompliantPPORunnerCfg):
    """Phase 1 keeps the benchmark PPO setup; only the extrinsics input and the privileged critic differ."""

    experiment_name = "anymal_d_bench_compliant_rma"
    obs_groups = RMA_OBS_GROUPS
    actor = RMA_ACTOR


@configclass
class BenchCompliantRmaAdaptRunnerCfg(RslRlDistillationRunnerCfg):
    """Phase 2 on a frozen phase-1 actor (`--checkpoint <phase-1 model.pt>`); paper: lr 5e-4, 4 mini-batches.

    Keep the default `--resume_optimizer_state`: with it off, rsl_rl expects a phase-2 checkpoint.
    """

    experiment_name = "anymal_d_bench_compliant_rma_adapt"
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    obs_groups = {
        **RMA_OBS_GROUPS,
        "student": ["policy"],
        "teacher": ["policy"],
        "history": ["history"],
    }
    student = RslRlRmaStudentCfg()
    teacher = RMA_ACTOR
    algorithm = RslRlRmaAdaptationAlgorithmCfg()
