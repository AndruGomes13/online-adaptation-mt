"""`oamt-eval`: means of the episode log over finished episodes, loading policies, and the RMA history on the strip."""

import math
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from rsl_rl.models import RNNModel
from tensordict import TensorDict

from oamt.cli.eval import EpisodeMeans, ExportedPolicy, _is_torchscript, load_policy, rollout
from oamt.tasks.anymal_d.rma import HISTORY_LENGTH


def test_episode_means_weight_by_episodes_and_skip_nans_non_scalars_and_all_env_entries() -> None:
    means = EpisodeMeans()
    means.add(
        {
            "Episode_Reward/track": torch.tensor(1.0),
            "Metrics/fell": 1.0,
            "Metrics/speed_err": math.nan,  # undefined for every reset of this step
            "Episode_Termination/time_out": torch.tensor(0.5),
            "Curriculum/terrain_levels": 3.0,
            "Metrics/per_env": torch.ones(4),
        },
        num_episodes=1,
    )
    means.add({"Episode_Reward/track": 4.0, "Metrics/fell": 0.0, "Metrics/speed_err": 0.2}, 3)
    assert means.means() == pytest.approx(
        {"Episode_Reward/track": 13 / 4, "Metrics/fell": 1 / 4, "Metrics/speed_err": 0.2}
    )


class _Student(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_names = ["obs", "history"]

    def forward(self, obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        return obs - history.sum(dim=1)


def test_exported_policy_reads_the_groups_its_inputs_name(tmp_path: Path) -> None:
    torch.jit.script(_Student()).save(tmp_path / "student.pt")
    policy = ExportedPolicy(torch.jit.load(tmp_path / "student.pt"))
    assert policy.groups == ["policy", "history"]
    obs = TensorDict({"policy": torch.ones(2, 3), "history": torch.ones(2, 4, 3)}, batch_size=[2])
    assert torch.equal(policy(obs), torch.full((2, 3), -3.0))


def test_torchscript_exports_are_told_from_checkpoints(tmp_path: Path) -> None:
    torch.jit.script(_Student()).save(tmp_path / "student.pt")
    torch.save({"model_state_dict": _Student().state_dict()}, tmp_path / "model_1.pt")
    assert _is_torchscript(str(tmp_path / "student.pt"))
    assert not _is_torchscript(str(tmp_path / "model_1.pt"))


def test_strip_and_course_keep_the_rma_history() -> None:
    from oamt.course.env import CourseEnvCfg  # noqa: PLC0415  # the eval CLI loads the task registry
    from oamt.strip.env import StripEnvCfg  # noqa: PLC0415

    for cfg in (StripEnvCfg(), CourseEnvCfg()):
        groups = {n for n, g in vars(cfg.observations).items() if g is not None}
        assert groups == {"policy", "history"}
        history = cfg.observations.history  # ty: ignore[missing-attribute]  # added by `Walk`
        assert history.history_length == HISTORY_LENGTH and history.velocity_commands is None


class _FakeBase:
    """Env i's episodes last 2 + i % 3 steps and time out; its reward is the action, its command i % 3."""

    max_episode_length, step_dt, device = 4, 0.5, "cpu"

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.lengths = 2 + torch.arange(num_envs) % 3
        self.steps = torch.zeros(num_envs, dtype=torch.long)
        self.returns = torch.zeros(num_envs)
        self.extras: dict[str, object] = {}
        zero = SimpleNamespace(torch=torch.zeros(num_envs, 3))
        self.scene = {
            "robot": SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=zero, root_ang_vel_b=zero))
        }
        command = (torch.arange(num_envs) % 3).float()[:, None].expand(-1, 3)
        self.command_manager = SimpleNamespace(get_command=lambda name: command)
        self.termination_manager = SimpleNamespace(
            active_terms=["time_out"], get_term=lambda term: self.steps >= self.lengths
        )

    @staticmethod
    def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
        return {"Fake/return": sum(cast(float, r["return"]) for r in records) / len(records)}

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        ids = torch.arange(self.num_envs)[env_ids]
        self.extras["log"] = {"Metrics/return": self.returns[ids].mean().item()}
        records = [{"env": i, "return": self.returns[i].item()} for i in ids.tolist()]
        cast("list[dict[str, object]]", self.extras["episodes"]).extend(records)
        self.steps[ids], self.returns[ids] = 0, 0.0


class _FakeEnv:
    num_actions = 1

    def __init__(self, num_envs: int) -> None:
        self.unwrapped = _FakeBase(num_envs)

    def get_observations(self) -> TensorDict:
        return TensorDict(
            {"policy": torch.zeros(self.unwrapped.num_envs, 1)},
            batch_size=[self.unwrapped.num_envs],
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
        base = self.unwrapped
        base.extras["episodes"] = []
        base.steps += 1
        base.returns += actions[:, 0]
        dones = base.steps >= base.lengths
        base.extras["time_outs"] = dones.clone()
        rewards = actions[:, 0].clone()
        if dones.any():
            base._reset_idx(dones.nonzero().squeeze(-1))  # noqa: SLF001  # the instance's, which the rollout wraps
        return self.get_observations(), rewards, dones, base.extras


class _Constant:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, obs: TensorDict) -> torch.Tensor:
        return torch.full((obs.batch_size[0], 1), self.value)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass


def test_a_batched_rollout_gives_each_policy_what_it_gets_alone() -> None:
    policies = [_Constant(1.0), _Constant(3.0)]
    alone = [rollout(_FakeEnv(6), [p], episodes_per_env=2)[0] for p in policies]
    together = rollout(_FakeEnv(12), policies, episodes_per_env=2)
    assert together == alone
    # steps 2-4 count; steps 6 and 8 mix restarted and counted episodes, so the env log skips them; the records
    # take every counted episode
    metrics = cast("dict[str, float]", alone[1]["episode_metrics"])
    assert metrics["Metrics/return"] == pytest.approx((6 * 2 + 9 * 2 + 9 * 4) / 8)
    assert metrics["Fake/return"] == pytest.approx(9.0)
    assert alone[1]["num_episodes"] == 12


def test_a_checkpoint_gets_the_actor_its_run_trained(tmp_path: Path) -> None:
    # as Isaac Lab saves a run: tuples tagged, the critic on a group the eval env lacks
    actor = {"class_name": "RNNModel", "hidden_dims": (8,), "rnn_type": "gru", "rnn_hidden_dim": 4}
    cfg = {"actor": actor, "obs_groups": {"actor": ["policy"], "critic": ["privileged"]}}
    dump_yaml(str(tmp_path / "params" / "agent.yaml"), cfg)
    obs = _FakeEnv(1).get_observations()
    trained = RNNModel(
        obs, {"actor": ["policy"]}, "actor", 1, hidden_dims=(8,), rnn_type="gru", rnn_hidden_dim=4
    )
    torch.save({"actor_state_dict": trained.state_dict()}, tmp_path / "model_1.pt")

    env = _FakeEnv(6)
    policy = load_policy(env, RslRlOnPolicyRunnerCfg(), str(tmp_path / "model_1.pt"), "cpu")
    assert isinstance(policy, RNNModel)
    assert torch.equal(policy(env.get_observations()), trained.eval()(env.get_observations()))
    # each policy keeps its memory on its own envs
    alone = rollout(_FakeEnv(6), [policy], episodes_per_env=2)
    # and forgets it at each episode's end: episodes of one length (env i % 3) return the same
    returns: dict[int, set[float]] = defaultdict(set)
    for record in cast("list[dict[str, float]]", alone[0]["episodes"]):
        returns[int(record["env"]) % 3].add(round(record["return"], 6))
    assert all(len(values) == 1 for values in returns.values())
    assert rollout(_FakeEnv(12), [policy, _Constant(3.0)], episodes_per_env=2)[0] == alone[0]
