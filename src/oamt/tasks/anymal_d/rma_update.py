"""A small update on top of the RMA controller, learned on one arena ground (`Oamt-Arena-<Ground>-AnymalD-RmaUpdate`)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from oamt.rma.cfg import RslRlRmaUpdateActorCfg, RslRlUpdatePpoAlgorithmCfg
from oamt.tasks.anymal_d.bench import BenchPPORunnerCfg
from oamt.tasks.rma import RMA_ACTOR


@configclass
class ArenaRmaUpdateRunnerCfg(BenchPPORunnerCfg):
    """PPO on an arena ground from an RMA phase-2 checkpoint (`--checkpoint`), the arm set by `agent.actor.arm=`.

    The critic is new and reads the policy observation alone, as the arena has no privileged ones; the policy
    stands still for its first `critic_warmup` updates. Real steps: the env count x 24 x the iterations.
    """

    experiment_name = "anymal_d_arena_rma_update"
    run_name = "update"
    max_iterations = 500
    obs_groups = {"actor": ["policy"], "critic": ["policy"], "history": ["history"]}
    actor = RslRlRmaUpdateActorCfg(
        hidden_dims=RMA_ACTOR.hidden_dims,
        activation=RMA_ACTOR.activation,
        obs_normalization=RMA_ACTOR.obs_normalization,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        latent_dim=RMA_ACTOR.latent_dim,
        latent_activation=RMA_ACTOR.latent_activation,
    )

    def __post_init__(self) -> None:
        super().__post_init__()  # ty: ignore[missing-attribute]  # configclass adds it
        ppo = {k: v for k, v in vars(self.algorithm).items() if k != "class_name"}
        self.algorithm = RslRlUpdatePpoAlgorithmCfg(**ppo, critic_warmup=10)
