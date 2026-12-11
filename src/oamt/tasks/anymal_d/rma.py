"""RMA on the compliant and Mixed(-Sand) grounds: phase 1 (base policy + env-factor encoder), phase 2 (adaptation module).

Upstream (compliant ground): robotic_world_model `config/anymal_d_ground/` (newton-eval, #25).
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from oamt.sand import contacts as sand_contacts
from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.anymal_d.bench import (
    BenchCompliantEnvCfg,
    BenchCompliantPPORunnerCfg,
    BenchMixedEnvCfg,
    BenchMixedPPORunnerCfg,
    BenchMixedSandEnvCfg,
    BenchMixedSandPPORunnerCfg,
)
from oamt.tasks.anymal_d.common import FOOT_NAMES, ObservationsCfgRwm
from oamt.tasks.rma import (
    RMA_ACTOR,
    RMA_OBS_GROUPS,
    HeightScanCfg,
    RmaAdaptRunnerCfg,
    add_ground_scans,
    add_history,
    height_scan_term,
)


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
class EnvFactorsCfgMixed(EnvFactorsCfg):
    height_patch = height_scan_term("height_patch")


@configclass
class EnvFactorsCfgMixedSand(EnvFactorsCfgMixed):
    sand = ObsTerm(
        func=sand_contacts.sand_factors,
        params={
            "feet_cfg": SceneEntityCfg("robot", body_names=list(FOOT_NAMES), preserve_order=True)
        },
    )


@configclass
class ObservationsCfgRma(ObservationsCfgRwm):
    env_factors: EnvFactorsCfg = EnvFactorsCfg()
    history: ObsGroup | None = None


@configclass
class ObservationsCfgRmaMixed(ObservationsCfgRma):
    env_factors: EnvFactorsCfgMixed = EnvFactorsCfgMixed()
    height_scan: HeightScanCfg = HeightScanCfg()


@configclass
class ObservationsCfgRmaMixedSand(ObservationsCfgRmaMixed):
    env_factors: EnvFactorsCfgMixedSand = EnvFactorsCfgMixedSand()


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
    """Phase 1 on Mixed; the env factors add a 15-point height patch under the body, the critic a 187-point scan."""

    observations: ObservationsCfgRmaMixed = ObservationsCfgRmaMixed()

    def __post_init__(self) -> None:
        super().__post_init__()
        add_ground_scans(self, "base")


@configclass
class BenchMixedRmaAdaptEnvCfg(BenchMixedRmaEnvCfg):
    """Phase 2 and evaluation: also `history`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_history(self.observations)


@configclass
class BenchMixedSandRmaEnvCfg(BenchMixedSandEnvCfg):
    """Phase 1 on Mixed-Sand: Mixed's env factors plus the sand's (`sand_factors`)."""

    observations: ObservationsCfgRmaMixedSand = ObservationsCfgRmaMixedSand()

    def __post_init__(self) -> None:
        super().__post_init__()
        add_ground_scans(self, "base")


@configclass
class BenchMixedSandRmaAdaptEnvCfg(BenchMixedSandRmaEnvCfg):
    """Phase 2 and evaluation: also `history`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_history(self.observations)


@configclass
class BenchCompliantRmaPPORunnerCfg(BenchCompliantPPORunnerCfg):
    """Phase 1 keeps the benchmark PPO setup; only the extrinsics input and the privileged critic differ."""

    experiment_name = "anymal_d_bench_compliant_rma"
    obs_groups = RMA_OBS_GROUPS
    actor = RMA_ACTOR


@configclass
class BenchCompliantRmaAdaptRunnerCfg(RmaAdaptRunnerCfg):
    experiment_name = "anymal_d_bench_compliant_rma_adapt"


@configclass
class BenchMixedRmaPPORunnerCfg(BenchMixedPPORunnerCfg):
    experiment_name = "anymal_d_bench_mixed_rma"
    obs_groups = {**RMA_OBS_GROUPS, "critic": ["policy", "env_factors", "height_scan"]}
    actor = RMA_ACTOR


@configclass
class BenchMixedRmaAdaptRunnerCfg(BenchCompliantRmaAdaptRunnerCfg):
    experiment_name = "anymal_d_bench_mixed_rma_adapt"


@configclass
class BenchMixedSandRmaPPORunnerCfg(BenchMixedSandPPORunnerCfg):
    experiment_name = "anymal_d_bench_mixed_sand_rma"
    obs_groups = {**RMA_OBS_GROUPS, "critic": ["policy", "env_factors", "height_scan"]}
    actor = RMA_ACTOR


@configclass
class BenchMixedSandRmaAdaptRunnerCfg(RmaAdaptRunnerCfg):
    experiment_name = "anymal_d_bench_mixed_sand_rma_adapt"
