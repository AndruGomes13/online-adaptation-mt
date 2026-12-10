"""`oamt-eval`'s episode counting and means, policy loading, and the RMA history on the strip and course."""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from isaaclab.utils.io import dump_yaml
from rsl_rl.models import RNNModel
from tensordict import TensorDict

from oamt.cli.eval import EpisodeMeans, ExportedPolicy, _is_torchscript, load_policy, rollout
from oamt.course.env import CourseEnvCfg
from oamt.strip.env import StripEnvCfg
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


class _FakeBase:
    """Env i's episodes last 2 + i % 3 steps and time out; its reward is the action, its command i % 3."""

    step_dt, device = 0.5, "cpu"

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
            active_terms=["time_out"], get_term=lambda term: self.extras["time_outs"]
        )

    @staticmethod
    def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
        return {"Fake/return": sum(cast(float, r["return"]) for r in records) / len(records)}

    def _reset_idx(self, ids: torch.Tensor) -> None:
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
        if dones.any():
            base._reset_idx(dones.nonzero().squeeze(-1))  # noqa: SLF001  # as Isaac Lab's step does
        return self.get_observations(), actions[:, 0].clone(), dones, base.extras


class _Constant:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, obs: TensorDict) -> torch.Tensor:
        return torch.full((obs.batch_size[0], 1), self.value)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass


def test_rollout_counts_each_envs_first_episodes_only() -> None:
    result = rollout(_FakeEnv(6), [_Constant(3.0)], episodes_per_env=2)[0]
    # the 2-step envs restart twice while the 4-step ones finish their second episode, at step 8
    assert result["num_episodes"] == 12
    assert result["mean_return"] == pytest.approx(9.0)
    assert result["mean_episode_length_s"] == pytest.approx(1.5)
    assert result["fall_rate"] == 0.0
    # each env's counted steps, 2 + i % 3 per episode, at command error i % 3
    assert result["ang_vel_z_tracking_error_radps"] == pytest.approx((1 * 6 + 2 * 8) / 18)
    metrics = cast("dict[str, float]", result["episode_metrics"])
    assert metrics["Fake/return"] == pytest.approx(9.0)
    # steps 6 and 8 log the restarted 2-step envs' episodes (return 6) along with the counted ones
    assert metrics["Metrics/return"] == pytest.approx(
        (6 * 2 + 9 * 2 + 9 * 4 + 7.5 * 2 + 9 * 2) / 12
    )
    assert metrics["Termination/time_out"] == 1.0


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


def test_is_torchscript_tells_exports_from_checkpoints(tmp_path: Path) -> None:
    torch.jit.script(_Student()).save(tmp_path / "student.pt")
    torch.save({"model_state_dict": _Student().state_dict()}, tmp_path / "model_1.pt")
    assert _is_torchscript(str(tmp_path / "student.pt"))
    assert not _is_torchscript(str(tmp_path / "model_1.pt"))


def test_strip_and_course_keep_the_rma_history() -> None:
    for cfg in (StripEnvCfg(), CourseEnvCfg()):
        groups = {n for n, g in vars(cfg.observations).items() if g is not None}
        assert groups == {"policy", "history"}
        history = cfg.observations.history  # ty: ignore[missing-attribute]  # added by `Walk`
        assert history.history_length == HISTORY_LENGTH and history.velocity_commands is None


def test_a_checkpoint_gets_the_actor_its_run_trained(tmp_path: Path) -> None:
    # the critic reads a group the env lacks; dump_yaml tags the tuple as Isaac Lab's runs do
    actor = {"class_name": "RNNModel", "hidden_dims": (8,), "rnn_type": "gru", "rnn_hidden_dim": 4}
    cfg = {"actor": actor, "obs_groups": {"actor": ["policy"], "critic": ["privileged"]}}
    dump_yaml(str(tmp_path / "params" / "agent.yaml"), cfg)
    obs = _FakeEnv(1).get_observations()
    trained = RNNModel(
        obs, {"actor": ["policy"]}, "actor", 1, hidden_dims=(8,), rnn_type="gru", rnn_hidden_dim=4
    ).eval()
    torch.save({"actor_state_dict": trained.state_dict()}, tmp_path / "model_1.pt")

    env = _FakeEnv(6)
    policy = load_policy(env, str(tmp_path / "model_1.pt"), "cpu")
    assert torch.equal(policy(env.get_observations()), trained(env.get_observations()))
    result = rollout(env, [policy], episodes_per_env=2)[0]
    # memory cleared at each episode's end: an episode of L steps returns the trained actor's first L actions
    trained.reset()
    returns = torch.cat([trained(obs) for _ in range(4)])[:, 0].cumsum(0)
    assert result["mean_return"] == pytest.approx(returns[1:].mean().item())
    # each policy keeps its memory on its own envs
    assert rollout(_FakeEnv(12), [policy, _Constant(3.0)], episodes_per_env=2)[0] == result


def test_a_batched_rollout_gives_each_policy_what_it_gets_alone() -> None:
    policies = [_Constant(1.0), _Constant(3.0)]
    alone = [rollout(_FakeEnv(6), [p], episodes_per_env=2)[0] for p in policies]
    # the blocks' env logs differ, so resetting all blocks in one call would mix them
    assert rollout(_FakeEnv(12), policies, episodes_per_env=2) == alone
