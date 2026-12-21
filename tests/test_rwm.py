"""Checks on where the RWM port meets Isaac Lab: the world model learns from its reset-only `final_obs` dict."""

import copy
from typing import cast

import pytest
import torch
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import rsl_rl_load_cfg
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from oamt.rwm.algorithms.mbpo_ppo import MBPOPPO
from oamt.rwm.env.differentiable_task import DifferentiableTask, EuclideanStateRepresentation, State
from oamt.rwm.storage.replay_buffer import ReplayBuffer

EPISODE_LENGTH = 5


class ScalarTask(DifferentiableTask):
    num_labels = 1
    action_history_length = 1

    def __init__(self, env: VecEnv, device: str) -> None:
        self.representation = EuclideanStateRepresentation(1)

    def actor_obs(
        self, state: State, goal: torch.Tensor, context: torch.Tensor, prev_actions: torch.Tensor
    ) -> TensorDict:
        frame = torch.cat((state[0], prev_actions[..., -1, :]), -1)
        return TensorDict({"policy": frame}, batch_size=frame.shape[:-1])

    def advance(
        self, next_state: State, goal: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return goal, context

    def reward(
        self,
        state: State,
        actions: torch.Tensor,
        next_state: State,
        goal: torch.Tensor,
        prev_actions: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return 1 - next_state[0].square().squeeze(-1)

    def termination_prob(
        self, next_state: State, goal: torch.Tensor, labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        return torch.zeros_like(next_state[0][..., 0]) if labels is None else labels[..., 0]


class ResetOnlyFinalObsEnv(VecEnv):
    """Like Isaac Lab's ManagerBasedRLEnv: `final_obs` for every env on steps with a reset, stale otherwise.

    The label is set on the last step of an episode and cleared by the reset, as a contact sensor's history is.
    """

    def __init__(self) -> None:
        self.num_envs, self.num_actions, self.device, self.cfg = 4, 1, "cpu", {}
        self.max_episode_length = EPISODE_LENGTH
        self.episode_length_buf = torch.arange(4)  # staggered resets
        self.position = torch.zeros(4, 1)
        self.previous = torch.zeros(4, 1)
        self.extras: dict[str, object] = {}

    def get_observations(self) -> TensorDict:
        frame = torch.cat((self.position, self.previous), dim=-1)
        ended = (self.episode_length_buf >= EPISODE_LENGTH).float().unsqueeze(-1)
        return TensorDict(
            {
                "policy": frame,
                "state": self.position.clone(),
                "goal": torch.zeros(4, 0),
                "labels": ended,
            },
            batch_size=[4],
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
        self.position.add_(0.1 * actions.clamp(-1, 1))
        self.previous.copy_(actions)
        self.episode_length_buf += 1
        dones = self.episode_length_buf >= EPISODE_LENGTH
        if dones.any():
            self.extras["final_obs"] = dict(self.get_observations().items())
            self.position[dones] = 0.0
            self.previous[dones] = 0.0
            self.episode_length_buf[dones] = 0
        rewards = 1 - self.position[:, 0].square()
        self.extras["time_outs"] = torch.zeros_like(dones)
        return (
            self.get_observations(),
            rewards,
            dones.long(),
            self.extras,
        )  # long, as RslRlVecEnvWrapper's


def _cfg(**algorithm: object) -> dict[str, object]:
    return {
        "algorithm": {
            "class_name": "oamt.rwm.algorithms.mbpo_ppo:MBPOPPO",
            "task_cfg": {"class_name": ScalarTask},
            "world_model_cfg": {
                "model": {
                    "class_name": "oamt.rwm.extensions.recurrent_dynamics:RecurrentWorldModel",
                    "ensemble_size": 2,
                    "rnn_hidden_dim": 8,
                    "rnn_num_layers": 1,
                    "hidden_dims": (8,),
                    "label_hidden_dims": (8,),
                },
                "history_length": 2,
                "window_length": 2,
                "num_updates": 1,
                "batch_size": 8,
                "replay_buffer_capacity": 64,
                "eval_trajectory_length": 2,
                "eval_interval": 1,
            },
            "num_imagined_envs": 8,
            "horizon": 3,
            "max_imagined_episode_length": 4,
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            **algorithm,
        },
        "num_steps_per_env": 6,
        "save_interval": 100,
        "multi_gpu": None,
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["policy"],
            "state": ["state"],
            "goal": ["goal"],
            "labels": ["labels"],
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": (8,),
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": (8,)},
    }


def test_world_model_learns_labels_from_the_observations_before_a_reset() -> None:
    torch.manual_seed(0)
    runner = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg())
    runner.learn(2)
    assert isinstance(runner.alg, MBPOPPO)
    replay = runner.alg.dynamics.storage
    assert replay.transitions is not None
    stored = replay.transitions[: replay.num_steps]
    # each episode ends with its label set; nothing else carries it, so a stale or post-reset obs would show
    assert torch.equal(stored["labels"][..., 0].bool(), stored["dones"])
    assert stored["dones"].any() and not stored["window_break"].any()


def test_nonfinite_terminal_states_stay_out_of_world_model_updates() -> None:
    class DivergingEnv(ResetOnlyFinalObsEnv):
        def step(
            self, actions: torch.Tensor
        ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
            obs, rewards, dones, extras = super().step(actions)
            if dones.any():
                final_obs = cast(dict[str, torch.Tensor], extras["final_obs"])
                final_obs["state"][dones.bool()] = torch.nan
            return obs, rewards, dones, extras

    torch.manual_seed(0)
    # The runner's default is to abort on nonfinite outputs before updating. Exercise replay with that guard off.
    runner = OnPolicyRunner(DivergingEnv(), _cfg() | {"check_for_nan": False})
    runner.learn(2)
    assert isinstance(runner.alg, MBPOPPO)
    dynamics = runner.alg.dynamics
    replay = dynamics.storage
    assert replay.transitions is not None
    stored = replay.transitions[: replay.num_steps]
    assert stored["invalid"].any() and torch.equal(stored["invalid"], stored["dones"])
    assert stored["labels"][stored["invalid"]].eq(1).all()
    window, valid = replay.sample_sequence(128, ("next_state",), length=3, history_length=2)
    assert valid[:, 2].all() and window["next_state"].isfinite().all()
    assert all(parameter.isfinite().all() for parameter in dynamics.world_model.parameters())


def test_replay_of_only_nonfinite_transitions_is_not_ready() -> None:
    runner = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg())
    assert isinstance(runner.alg, MBPOPPO)
    dynamics = runner.alg.dynamics
    final = runner.env.get_observations()
    final["state"].fill_(torch.inf)
    transition = final.select("state", "goal").clone()
    transition["context"] = transition["goal"]
    transition["actions"] = torch.zeros(4, 1)
    dynamics.observe(transition, final, final, torch.ones(4, dtype=torch.bool))
    dynamics.advance()
    assert not dynamics.ready
    with pytest.raises(RuntimeError, match="without a valid transition"):
        dynamics.storage.sample_sequence(1, ("state",))


def test_replay_windows_stop_at_invalid_steps_in_both_directions() -> None:
    replay = ReplayBuffer(num_envs=1, capacity=6)
    for i in range(8):  # exercise slot wrap-around too
        invalid = i == 4
        replay.add_transition(
            TensorDict(
                {
                    "state": torch.tensor([torch.nan if invalid else float(i)]),
                    "dones": torch.tensor([False]),
                    "invalid": torch.tensor([invalid]),
                },
                batch_size=[1],
            )
        )
    windows, valid = replay.sample_sequence(256, ("state",), length=3, history_length=2)
    states = windows["state"]
    assert states.isfinite().all() and valid[:, 2].all()
    assert (states.masked_fill(~valid, 0).amax(1) < 4).any()
    assert (states.masked_fill(~valid, torch.inf).amin(1) > 4).any()
    assert not ((valid & (states < 4)).any(1) & (valid & (states > 4)).any(1)).any()
    counts = replay.compute_complete_window_counts(3)
    windows, _ = replay.sample_sequence(10, ("state",), length=3, complete_window_counts=counts)
    assert windows["state"].eq(torch.arange(5, 8)).all()


def test_replay_samples_valid_transitions_uniformly() -> None:
    torch.manual_seed(0)
    replay = ReplayBuffer(num_envs=2, capacity=12)
    for i in range(6):
        replay.add_transition(
            TensorDict(
                {
                    "env": torch.arange(2),
                    "dones": torch.zeros(2, dtype=torch.bool),
                    "invalid": torch.tensor([i > 0, False]),
                },
                batch_size=[2],
            )
        )
    window, _ = replay.sample_sequence(7000, ("env",))
    # env 0 holds one of the seven valid transitions
    assert abs(window["env"].eq(0).float().mean() - 1 / 7) < 0.03


def test_a_checkpoint_gives_its_world_model_to_a_fresh_policy() -> None:
    torch.manual_seed(0)
    source = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg()).alg
    assert isinstance(source, MBPOPPO)
    runner = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg(load_policy=False))
    alg = runner.alg
    assert isinstance(alg, MBPOPPO)
    actor = copy.deepcopy(alg.actor.state_dict())
    # what Isaac Lab's train CLI passes without --resume_optimizer_state
    assert not alg.load(source.save(), rsl_rl_load_cfg(runner, False), True)
    for name, value in alg.dynamics.world_model.state_dict().items():
        assert torch.equal(value, source.dynamics.world_model.state_dict()[name])
    for name, value in alg.actor.state_dict().items():
        assert torch.equal(value, actor[name])


def test_the_anchor_holds_the_policy_near_the_one_it_starts_from() -> None:
    def drift(anchor_weight: float) -> float:
        torch.manual_seed(0)
        runner = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg(anchor_weight=anchor_weight))
        actor = runner.alg.actor
        obs = TensorDict({"policy": torch.randn(64, 2)}, batch_size=64)
        before = actor(obs)
        runner.learn(20)
        return (actor(obs) - before).abs().mean().item()

    assert drift(100.0) < 0.2 * drift(0.0)


def test_update_counts_the_real_episodes_and_terminations_since_the_last() -> None:
    torch.manual_seed(0)
    env = ResetOnlyFinalObsEnv()
    alg = OnPolicyRunner(env, _cfg()).alg
    assert isinstance(alg, MBPOPPO)
    obs = env.get_observations()
    for _ in range(2):  # iterations
        episodes = terminations = 0
        for _ in range(6):  # num_steps_per_env
            obs, rewards, dones, extras = env.step(alg.act(obs))
            # env 0 times out, the others fall
            extras["time_outs"] = dones.bool() & (torch.arange(4) == 0)
            episodes += int(dones.sum())
            terminations += int(dones[1:].sum())
            alg.process_env_step(obs, rewards, dones, extras)
        alg.compute_returns(obs)
        stats = alg.update()[1]
        assert 0 < terminations < episodes
        assert (stats["Real/episodes"], stats["Real/terminations"]) == (episodes, terminations)


def test_recorder_takes_a_fall_from_the_observations_before_the_reset() -> None:
    from oamt.cli.rwm import _rollout  # noqa: PLC0415  # the CLI imports Isaac Lab's task registry

    data, ends = _rollout(ResetOnlyFinalObsEnv(), lambda obs: torch.ones(4, 1), 2 * EPISODE_LENGTH)
    state, action, label = data.unbind(-1)
    ended = label.bool()
    assert ended.sum(-1).eq(2).all()
    assert torch.equal(ends, ended)  # every reset here is a fall
    # 0.1 per step since the reset (0 after it); the first episodes are staggered by one step per env
    first = 0.1 * (EPISODE_LENGTH - torch.arange(4.0))
    expected = torch.stack((first, torch.full((4,), 0.1 * EPISODE_LENGTH)), -1)
    assert torch.allclose(state[ended].view(4, 2), expected)
    assert action.eq(1).all()


def test_without_the_critic_a_checkpoint_gives_the_actor_and_the_world_model() -> None:
    source = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg()).alg
    alg = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg(load_critic=False)).alg
    assert isinstance(source, MBPOPPO) and isinstance(alg, MBPOPPO)
    saved = source.save()
    saved["critic_state_dict"] = {"of": torch.zeros(1)}  # other observations, other shapes
    # the train CLI's selection: the algorithm's default, with the optimizer unless asked otherwise
    alg.load(saved, {**alg.get_default_load_cfg(), "critic": True, "optimizer": True}, True)
    for mine, theirs in (
        (alg.actor, source.actor),
        (alg.dynamics.world_model, source.dynamics.world_model),
    ):
        for a, b in zip(mine.parameters(), theirs.parameters(), strict=True):
            assert torch.equal(a, b)
