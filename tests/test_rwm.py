"""Checks on the pieces of the RWM port that are easy to get subtly wrong: sequence sampling across resets, and the combined real + imagination batches."""

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from oamt.rwm.algorithms.mbpo_ppo import _CombinedStorage
from oamt.rwm.cfg import RslRlMbrlPpoAlgorithmCfg
from oamt.rwm.envs.anymal_d_manager_based_mbrl_env import IMAGINATION_REWARD_TERMS
from oamt.rwm.storage import ReplayBuffer
from oamt.tasks.anymal_d.bench import BenchMixedPPORunnerCfg
from oamt.tasks.anymal_d.rwm import (
    BenchMixedFinetuneEnvCfg,
    BenchMixedFinetuneRunnerCfg,
    BenchMixedPretrainRunnerCfg,
)


def test_replay_sequences_never_cross_a_reset() -> None:
    num_envs, steps, seq = 3, 50, 8
    buffer = ReplayBuffer([2, 1, 0, 0, 1], 64, "cpu")
    terminations = torch.zeros(num_envs, steps, 1)
    terminations[:, 20] = 1.0  # every env resets after step 20
    state = (
        torch.arange(steps, dtype=torch.float)
        .view(1, steps, 1)
        .expand(num_envs, steps, 1)
        .repeat(1, 1, 2)
    )
    for t in range(steps):
        buffer.insert(
            [
                state[:, t : t + 1],
                torch.zeros(num_envs, 1, 1),
                None,
                None,
                terminations[:, t : t + 1],
            ]
        )
    torch.manual_seed(0)
    for state_batch, _, _, _, termination_batch in buffer.mini_batch_generator(seq, 5, 64):
        assert state_batch.shape == (64, seq, 2)
        # a reset may only sit on the last step of a sampled window
        assert not termination_batch[:, :-1].any()
        # windows are contiguous in time
        assert torch.equal(state_batch[:, 1:, 0] - state_batch[:, :-1, 0], torch.ones(64, seq - 1))


def _storage(num_envs: int, steps: int, keys: list[str]) -> RolloutStorage:
    obs = TensorDict({k: torch.zeros(num_envs, 4) for k in keys}, batch_size=[num_envs])
    storage = RolloutStorage("rl", num_envs, steps, obs, [2], "cpu")
    transition = RolloutStorage.Transition()
    for t in range(steps):
        transition.observations = TensorDict(
            {k: torch.full((num_envs, 4), float(t)) for k in keys}, batch_size=[num_envs]
        )
        transition.actions = torch.zeros(num_envs, 2)
        transition.rewards = torch.zeros(num_envs)
        transition.dones = torch.zeros(num_envs)
        transition.values = torch.zeros(num_envs, 1)
        transition.actions_log_prob = torch.zeros(num_envs)
        transition.distribution_params = (torch.zeros(num_envs, 2), torch.ones(num_envs, 2))
        storage.add_transition(transition)
    return storage


def test_combined_batches_concatenate_real_and_imagination() -> None:
    real = _storage(num_envs=4, steps=6, keys=["policy", "system_state"])
    imagination = _storage(num_envs=8, steps=3, keys=["policy"])
    batches = list(
        _CombinedStorage(real, imagination).mini_batch_generator(num_mini_batches=2, num_epochs=1)
    )
    assert len(batches) == 2
    for batch in batches:
        assert batch.observations is not None and batch.actions is not None
        assert batch.advantages is not None and batch.old_distribution_params is not None
        assert set(batch.observations.keys()) == {"policy"}  # only the groups imagination provides
        assert batch.observations.batch_size[0] == (4 * 6 + 8 * 3) // 2
        assert (
            batch.actions.shape[0]
            == batch.advantages.shape[0]
            == batch.old_distribution_params[0].shape[0]
            == batch.observations.batch_size[0]
        )


def test_replay_windows_stay_in_order_once_the_ring_has_wrapped() -> None:
    num_envs, steps, size, seq = 2, 100, 64, 8
    buffer = ReplayBuffer([1, 1, 0, 0, 1], size, "cpu")
    for t in range(steps):
        state = torch.full((num_envs, 1, 1), float(t))
        buffer.insert([state, torch.zeros(num_envs, 1, 1), None, None, torch.zeros(num_envs, 1, 1)])
    torch.manual_seed(0)
    for state_batch, *_ in buffer.mini_batch_generator(seq, 10, 64):
        steps_in_window = state_batch[:, :, 0]
        assert torch.equal(
            steps_in_window[:, 1:] - steps_in_window[:, :-1], torch.ones(64, seq - 1)
        )
        assert steps_in_window.min() >= steps - size  # only the newest `size` steps are in the ring


def test_imagination_covers_mixed_rewards() -> None:
    cfg = BenchMixedFinetuneEnvCfg()
    terms = {name for name, term in vars(cfg.rewards).items() if term is not None}
    assert terms <= IMAGINATION_REWARD_TERMS, terms - IMAGINATION_REWARD_TERMS


def test_mixed_rwm_matches_the_benchmark_policy() -> None:
    pre, bench = BenchMixedPretrainRunnerCfg(), BenchMixedPPORunnerCfg()
    assert pre.actor.hidden_dims == bench.actor.hidden_dims == [512, 256, 128]
    assert pre.max_iterations == bench.max_iterations == 1500
    assert (
        pre.system_dynamics.ensemble_size
        == BenchMixedFinetuneRunnerCfg().system_dynamics.ensemble_size
        == 5
    )
    fine = BenchMixedFinetuneRunnerCfg()
    assert fine.imagination.uncertainty_penalty_weight == -1.0
    assert fine.imagination.state_normalizer == pre.imagination.state_normalizer
    assert (fine.max_iterations, fine.system_dynamics_warmup_iterations) == (1500, 500)
    assert isinstance(pre.algorithm, RslRlMbrlPpoAlgorithmCfg)
    assert pre.algorithm.system_dynamics_mini_batch_size == 1000


def test_mixed_finetune_covers_every_column() -> None:
    cfg = BenchMixedFinetuneEnvCfg()
    gen = cfg.scene.terrain.terrain_generator
    assert (
        cfg.scene.num_envs == gen.num_cols
    )  # Isaac Lab: column = floor(i / (num_envs / num_cols))
    assert cfg.curriculum.terrain_levels is not None
