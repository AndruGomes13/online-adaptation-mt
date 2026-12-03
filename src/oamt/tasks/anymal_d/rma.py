"""RMA on the compliant ground: phase 1 (base policy + env-factor encoder), phase 2 (adaptation module).

Upstream: robotic_world_model `config/anymal_d_ground/` (newton-eval, #25).
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass, replace
from isaaclab_rl.rsl_rl import RslRlDistillationRunnerCfg, RslRlMLPModelCfg

from oamt.rma.cfg import RslRlRmaActorCfg, RslRlRmaAdaptationAlgorithmCfg, RslRlRmaStudentCfg
from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.anymal_d.bench import BenchCompliantEnvCfg, BenchCompliantPPORunnerCfg
from oamt.tasks.anymal_d.common import FOOT_NAMES, ObservationsCfgPretrain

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
