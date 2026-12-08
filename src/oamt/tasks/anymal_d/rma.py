"""RMA on the compliant and Mixed grounds: phase 1 (base policy + env-factor encoder), phase 2 (adaptation module).

Upstream: robotic_world_model `config/anymal_d_ground/` (newton-eval, #25), the compliant ground; Mixed is new here.
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import MultiMeshRayCasterCfg, patterns
from isaaclab.utils import configclass, replace
from isaaclab_rl.rsl_rl import RslRlDistillationRunnerCfg, RslRlMLPModelCfg
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import ObservationsCfg

from oamt.rma.cfg import RslRlRmaActorCfg, RslRlRmaAdaptationAlgorithmCfg, RslRlRmaStudentCfg
from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.anymal_d.bench import (
    BenchCompliantEnvCfg,
    BenchCompliantPPORunnerCfg,
    BenchMixedEnvCfg,
    BenchMixedPPORunnerCfg,
)
from oamt.tasks.anymal_d.common import FOOT_NAMES, ObservationsCfgRwm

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


def _height_scan(sensor: str) -> ObsTerm:
    return ObsTerm(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg(sensor)}, clip=(-1.0, 1.0)
    )


@configclass
class EnvFactorsCfgMixed(EnvFactorsCfg):
    height_patch = _height_scan("height_patch")


@configclass
class HeightScanCfg(ObsGroup):
    height_scan = _height_scan("height_scanner")

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfgRma(ObservationsCfgRwm):
    env_factors: EnvFactorsCfg = EnvFactorsCfg()
    history: ObsGroup | None = None


@configclass
class ObservationsCfgRmaMixed(ObservationsCfgRma):
    env_factors: EnvFactorsCfgMixed = EnvFactorsCfgMixed()
    height_scan: HeightScanCfg = HeightScanCfg()


def add_history(observations: ObservationsCfg) -> None:
    """`history`: the last policy observations without the command, oldest first; RMA phase 2 acts on it."""
    history = replace(observations.policy)
    history.velocity_commands = None
    history.history_length = HISTORY_LENGTH
    history.flatten_history_dim = False  # (num_envs, time, features) for the 1-D CNN
    observations.history = history  # ty: ignore[missing-attribute]  # not every observations cfg declares it


def _ground_scanner(size: list[float], resolution: float) -> MultiMeshRayCasterCfg:
    """Yaw-aligned grid under the base that hits the compliant box tops, not the plane sunk below them."""
    return MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=resolution, size=size),
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/ground", merge_prim_meshes=True, track_mesh_transforms=False
            )
        ],
    )


@configclass
class BenchCompliantRmaEnvCfg(BenchCompliantEnvCfg):
    """Phase 1: the DR task plus the privileged `env_factors` group."""

    observations: ObservationsCfgRma = ObservationsCfgRma()


@configclass
class BenchCompliantRmaAdaptEnvCfg(BenchCompliantRmaEnvCfg):
    """Phase 2 and evaluation: also `history`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_history(self.observations)


@configclass
class BenchMixedRmaEnvCfg(BenchMixedEnvCfg):
    """Phase 1 on the Mixed terrain: the env factors add a 15-point height patch; the critic adds the 187-point scan."""

    observations: ObservationsCfgRmaMixed = ObservationsCfgRmaMixed()

    def __post_init__(self) -> None:
        super().__post_init__()
        scan, patch = _ground_scanner([1.6, 1.0], 0.1), _ground_scanner([0.8, 0.4], 0.2)
        scan.update_period = patch.update_period = self.decimation * self.sim.dt
        self.scene.height_scanner = scan
        self.scene.height_patch = patch  # ty: ignore[missing-attribute]  # the scene takes any sensor field


@configclass
class BenchMixedRmaAdaptEnvCfg(BenchMixedRmaEnvCfg):
    """Phase 2 and evaluation of every method: also `history`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_history(self.observations)


RMA_OBS_GROUPS = {
    "actor": ["policy"],
    "critic": ["policy", "env_factors"],
    "env_factors": ["env_factors"],
}
MIXED_RMA_OBS_GROUPS = {**RMA_OBS_GROUPS, "critic": [*RMA_OBS_GROUPS["critic"], "height_scan"]}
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


@configclass
class BenchMixedRmaPPORunnerCfg(BenchMixedPPORunnerCfg):
    experiment_name = "anymal_d_bench_mixed_rma"
    obs_groups = MIXED_RMA_OBS_GROUPS
    actor = RMA_ACTOR


@configclass
class BenchMixedRmaAdaptRunnerCfg(BenchCompliantRmaAdaptRunnerCfg):
    """Phase 2 on Mixed with the Compliant hyperparameters (1000 iterations)."""

    experiment_name = "anymal_d_bench_mixed_rma_adapt"
    obs_groups = {
        **MIXED_RMA_OBS_GROUPS,
        "student": ["policy"],
        "teacher": ["policy"],
        "history": ["history"],
    }
