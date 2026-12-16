"""Isaac Lab's G1 rough task on the benchmark grounds, blind and on PhysX, plus RMA.

Isaac Lab's G1 randomizes no CoM, so the env factors' CoM offset is 0.
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg
from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg

from oamt.grounds.soil import Foot
from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.bench import (
    EventsCfgTiles,
    blind_on_physx,
    use_mixed_ground,
    use_varied_flat_ground,
)
from oamt.tasks.g1.rwm import FOOT, ObservationsCfgRwm
from oamt.tasks.perception import PERCEPTIVE_OBS_GROUPS, add_perception, g1_symmetric_states
from oamt.tasks.rma import (
    RMA_ACTOR,
    RMA_OBS_GROUPS,
    HeightScanCfg,
    RmaAdaptRunnerCfg,
    add_ground_scans,
    add_history,
    height_scan_term,
)
from oamt.tasks.symmetry import compute_symmetric_states, use_symmetry

FOOT_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]
BASE = "torso_link"


@configclass
class G1BenchEnvCfg(G1RoughEnvCfg):
    observations: ObservationsCfgRwm = ObservationsCfgRwm()
    foot: Foot = FOOT
    perception_body: str = BASE  # the height map's centre (`oamt.tasks.perception`)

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
class G1BenchFlatVariedEnvCfg(G1BenchEnvCfg):
    """Blind on flat ground whose stiffness and friction vary as on Mixed."""

    events: EventsCfgTiles = EventsCfgTiles()

    def __post_init__(self) -> None:
        super().__post_init__()
        use_varied_flat_ground(self)


G1BenchFlatVariedSymEnvCfg = G1BenchFlatVariedEnvCfg  # the runner adds the symmetry
G1BenchMixedSymEnvCfg = G1BenchMixedEnvCfg  # the runner adds the symmetry


@configclass
class G1BenchMixedPerceptiveEnvCfg(G1BenchMixedEnvCfg):
    """The blind task plus the `perception` group, the height map around the torso."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_perception(self, self.perception_body)


@configclass
class EnvFactorsCfg(ObsGroup):
    env_factors = ObsTerm(
        func=oamt_mdp.ground_and_body_factors,
        params={"foot_body_names": FOOT_NAMES, "base_body_name": BASE, "include_body": True},
    )
    height_patch = height_scan_term("height_patch")
    friction = ObsTerm(func=oamt_mdp.foot_friction, params={"foot_body_names": FOOT_NAMES})


@configclass
class ObservationsCfgRma(ObservationsCfgRwm):
    env_factors: EnvFactorsCfg = EnvFactorsCfg()
    height_scan: HeightScanCfg = HeightScanCfg()
    history: ObsGroup | None = None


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
class G1BenchMixedPPORunnerCfg(G1RoughPPORunnerCfg):
    experiment_name = "g1_bench_mixed"


@configclass
class G1BenchMixedSymPPORunnerCfg(G1BenchMixedPPORunnerCfg):
    experiment_name = "g1_bench_mixed_sym"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        use_symmetry(self, compute_symmetric_states)


@configclass
class G1BenchFlatVariedSymPPORunnerCfg(G1BenchMixedSymPPORunnerCfg):
    experiment_name = "g1_bench_flat_varied_sym"


@configclass
class G1BenchMixedPerceptivePPORunnerCfg(G1BenchMixedPPORunnerCfg):
    experiment_name = "g1_bench_mixed_perceptive"
    obs_groups = PERCEPTIVE_OBS_GROUPS

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        use_symmetry(self, g1_symmetric_states)


@configclass
class G1BenchMixedRmaPPORunnerCfg(G1BenchMixedPPORunnerCfg):
    experiment_name = "g1_bench_mixed_rma"
    obs_groups = {**RMA_OBS_GROUPS, "critic": ["policy", "env_factors", "height_scan"]}
    actor = RMA_ACTOR


@configclass
class G1BenchMixedRmaAdaptRunnerCfg(RmaAdaptRunnerCfg):
    experiment_name = "g1_bench_mixed_rma_adapt"
