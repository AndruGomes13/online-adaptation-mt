"""Isaac Lab's G1 rough task on the benchmark grounds (Mixed, Mixed-Sand), blind and on PhysX, plus RMA.

Isaac Lab's G1 randomizes no CoM, so the env factors' CoM offset is 0.
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg
from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg

from oamt.grounds.soil import Foot
from oamt.sand import contacts as sand_contacts
from oamt.sand.rft_action import BoxColliderCfg, RFTBodyCfg
from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.bench import EventsCfgTiles, blind_on_physx, use_mixed_ground, use_mixed_sand_ground
from oamt.tasks.g1.rwm import FOOT, ObservationsCfgRwm
from oamt.tasks.rma import (
    RMA_ACTOR,
    RMA_OBS_GROUPS,
    HeightScanCfg,
    RmaAdaptRunnerCfg,
    add_ground_scans,
    add_history,
    height_scan_term,
)

FOOT_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]
BASE = "torso_link"
# The sand acts on the foot box the RFT was calibrated with (assets/sand/newton_g1_mu0.6.json: 0.205 x 0.074 x
# 0.055 m), centred on the sole of the soil's `FOOT` and resting on its bottom.
SAND_FOOT_SIZE = (0.205, 0.074, 0.055)
_SOLE_X, _SOLE_Z = FOOT.offset[0], FOOT.offset[2]
SAND_BODIES = [
    RFTBodyCfg(
        body_names=list(FOOT_NAMES),
        collider=BoxColliderCfg(
            box_min=(_SOLE_X - SAND_FOOT_SIZE[0] / 2, -SAND_FOOT_SIZE[1] / 2, _SOLE_Z),
            box_max=(
                _SOLE_X + SAND_FOOT_SIZE[0] / 2,
                SAND_FOOT_SIZE[1] / 2,
                _SOLE_Z + SAND_FOOT_SIZE[2],
            ),
        ),
    )
]


@configclass
class G1BenchEnvCfg(G1RoughEnvCfg):
    observations: ObservationsCfgRwm = ObservationsCfgRwm()
    foot: Foot = FOOT

    def __post_init__(self) -> None:
        super().__post_init__()
        blind_on_physx(self)
        # the same joint and body order on PhysX and Newton
        self.scene.robot.joint_ordering = "physx"
        self.scene.robot.body_ordering = "physx"


@configclass
class G1BenchMixedEnvCfg(G1BenchEnvCfg):
    events: EventsCfgTiles = EventsCfgTiles()

    def __post_init__(self) -> None:
        super().__post_init__()
        use_mixed_ground(self)


@configclass
class G1BenchMixedSandEnvCfg(G1BenchEnvCfg):
    events: EventsCfgTiles = EventsCfgTiles()

    def __post_init__(self) -> None:
        super().__post_init__()
        use_mixed_sand_ground(self, SAND_BODIES, BASE)


@configclass
class EnvFactorsCfg(ObsGroup):
    env_factors = ObsTerm(
        func=oamt_mdp.ground_and_body_factors,
        params={"foot_body_names": FOOT_NAMES, "base_body_name": BASE, "include_body": True},
    )
    height_patch = height_scan_term("height_patch")


@configclass
class ObservationsCfgRma(ObservationsCfgRwm):
    env_factors: EnvFactorsCfg = EnvFactorsCfg()
    height_scan: HeightScanCfg = HeightScanCfg()
    history: ObsGroup | None = None


@configclass
class EnvFactorsCfgSand(EnvFactorsCfg):
    sand = ObsTerm(
        func=sand_contacts.sand_factors,
        params={"feet_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True)},
    )


@configclass
class ObservationsCfgRmaSand(ObservationsCfgRma):
    env_factors: EnvFactorsCfgSand = EnvFactorsCfgSand()


@configclass
class G1BenchMixedRmaEnvCfg(G1BenchMixedEnvCfg):
    observations: ObservationsCfgRma = ObservationsCfgRma()

    def __post_init__(self) -> None:
        super().__post_init__()
        add_ground_scans(self, BASE)


@configclass
class G1BenchMixedRmaAdaptEnvCfg(G1BenchMixedRmaEnvCfg):
    """Phase 2 and evaluation: also `history`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_history(self.observations)


@configclass
class G1BenchMixedSandRmaEnvCfg(G1BenchMixedSandEnvCfg):
    observations: ObservationsCfgRmaSand = ObservationsCfgRmaSand()

    def __post_init__(self) -> None:
        super().__post_init__()
        add_ground_scans(self, BASE)


@configclass
class G1BenchMixedSandRmaAdaptEnvCfg(G1BenchMixedSandRmaEnvCfg):
    """Phase 2 and evaluation: also `history`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_history(self.observations)


@configclass
class G1BenchMixedPPORunnerCfg(G1RoughPPORunnerCfg):
    experiment_name = "g1_bench_mixed"


@configclass
class G1BenchMixedRmaPPORunnerCfg(G1BenchMixedPPORunnerCfg):
    experiment_name = "g1_bench_mixed_rma"
    obs_groups = {**RMA_OBS_GROUPS, "critic": ["policy", "env_factors", "height_scan"]}
    actor = RMA_ACTOR


@configclass
class G1BenchMixedRmaAdaptRunnerCfg(RmaAdaptRunnerCfg):
    experiment_name = "g1_bench_mixed_rma_adapt"


@configclass
class G1BenchMixedSandPPORunnerCfg(G1RoughPPORunnerCfg):
    experiment_name = "g1_bench_mixed_sand"


@configclass
class G1BenchMixedSandRmaPPORunnerCfg(G1BenchMixedSandPPORunnerCfg):
    experiment_name = "g1_bench_mixed_sand_rma"
    obs_groups = {**RMA_OBS_GROUPS, "critic": ["policy", "env_factors", "height_scan"]}
    actor = RMA_ACTOR


@configclass
class G1BenchMixedSandRmaAdaptRunnerCfg(RmaAdaptRunnerCfg):
    experiment_name = "g1_bench_mixed_sand_rma_adapt"
