"""RWM-U for the G1 on flat ground of varied stiffness and friction, and its adaptation in the arena."""

from isaaclab.utils import configclass

from oamt.tasks.g1.bench import G1BenchFlatVariedEnvCfg, G1BenchMixedPPORunnerCfg
from oamt.tasks.g1.rwm import STATE_STD, G1FlatWorldModelRunnerCfg


@configclass
class G1BenchFlatVariedRwmEnvCfg(G1BenchFlatVariedEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        # the world model learns from the observations before a reset (MBPOPPO.process_env_step)
        self.compute_final_obs = True


@configclass
class G1BenchFlatVariedRwmURunnerCfg(G1FlatWorldModelRunnerCfg):
    """Phase 1: the benchmark's PPO with an ensemble of five world models fitted alongside."""

    experiment_name = "g1_bench_flat_varied_rwm_u"

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        ppo = G1BenchMixedPPORunnerCfg()
        self.actor, self.critic, self.max_iterations = ppo.actor, ppo.critic, ppo.max_iterations
        world_model = self.algorithm.world_model_cfg
        world_model.model.state_std = list(STATE_STD)
        world_model.model.ensemble_size = 5
        world_model.batch_size = 2000  # windows per member, as the ANYmal-D's


@configclass
class G1ArenaAdaptRunnerCfg(G1BenchFlatVariedRwmURunnerCfg):
    """The ANYmal-D's `ArenaAdaptRunnerCfg` for the G1, `--checkpoint <Flat-Varied RWM-U phase 1>`."""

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
