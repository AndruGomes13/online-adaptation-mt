"""Checks on the two places the RWM port meets Isaac Lab 3.0.

The world model learns from Isaac Lab 3.0's reset-only `final_obs` dict, and a checkpoint loads through Isaac Lab
3.0's PPO load selection.
"""

import copy

import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from oamt.rwm.algorithms.mbpo_ppo import MBPOPPO
from oamt.rwm.env.differentiable_task import DifferentiableTask, EuclideanStateRepresentation, State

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
    """Like Isaac Lab 3.0's ManagerBasedRLEnv: `final_obs` for every env on steps with a reset, stale otherwise.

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


def test_checkpoint_loads_through_the_ppo_selection_of_the_train_cli() -> None:
    torch.manual_seed(0)
    source = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg()).alg
    assert isinstance(source, MBPOPPO)
    alg = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg(load_policy=False)).alg
    assert isinstance(alg, MBPOPPO)
    actor = copy.deepcopy(alg.actor.state_dict())
    # what Isaac Lab 3.0's `checkpoint_load_cfg` passes without --resume_optimizer_state
    ppo_selection = {
        "actor": True,
        "critic": True,
        "optimizer": False,
        "iteration": True,
        "rnd": True,
    }
    assert not alg.load(source.save(), ppo_selection, True)
    for name, value in alg.dynamics.world_model.state_dict().items():
        assert torch.equal(value, source.dynamics.world_model.state_dict()[name])
    for name, value in alg.actor.state_dict().items():
        assert torch.equal(value, actor[name])


def test_a_loaded_policy_keeps_its_actions_and_scales_its_noise() -> None:
    torch.manual_seed(0)
    source = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg()).alg
    alg = OnPolicyRunner(ResetOnlyFinalObsEnv(), _cfg(load_noise_scale=0.3)).alg
    alg.load(source.save(), None, True)
    obs = TensorDict({"policy": torch.randn(64, 2)}, batch_size=64)
    assert torch.equal(alg.actor(obs), source.actor(obs))
    scaled, noise = (a.actor.state_dict()["distribution.std_param"] for a in (alg, source))
    assert torch.allclose(scaled, 0.3 * noise)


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
