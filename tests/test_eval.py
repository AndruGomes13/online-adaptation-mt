"""`oamt-eval`'s episode counting and means, policy loading, and the RMA history on the strip and course."""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from isaaclab.utils.io import dump_yaml
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from oamt.cli.eval import EpisodeMeans, load_policy, rollout, shared_records
from oamt.course.env import CourseEnvCfg, G1CourseEnvCfg
from oamt.strip.env import G1StripEnvCfg, StripEnvCfg
from oamt.tasks.rma import HISTORY_LENGTH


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


class _FakeScene(dict[str, object]):
    sensors: dict[str, object] = {}  # none, so no foot slip


class _FakeBase:
    """Env i's episodes last 2 + i % 3 steps and time out; its reward is the action, its command i % 3.

    It weighs 9.81 N, walks at 1 m/s along x and spends 5 W.
    """

    step_dt, device = 0.5, "cpu"

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.lengths = 2 + torch.arange(num_envs) % 3
        self.steps = torch.zeros(num_envs, dtype=torch.long)
        self.returns = torch.zeros(num_envs)
        self.extras: dict[str, object] = {}

        def every(*values: float) -> SimpleNamespace:
            return SimpleNamespace(torch=torch.tensor(values).expand(num_envs, -1))

        data = SimpleNamespace(
            root_lin_vel_b=every(1.0, 0.0, 0.0),
            root_ang_vel_b=every(0.0, 0.0, 0.0),
            body_mass=every(0.75, 0.25),
            applied_torque=every(1.0, 1.0),
            joint_vel=every(3.0, -2.0),
        )
        self.scene = _FakeScene(robot=SimpleNamespace(data=data))
        command = (torch.arange(num_envs) % 3).float()[:, None].expand(-1, 3)
        self.command_manager = SimpleNamespace(get_command=lambda name: command)
        self.termination_manager = SimpleNamespace(
            active_terms=["time_out"],
            get_term=lambda term: self.extras["time_outs"],
            terminated=torch.zeros(num_envs, dtype=torch.bool),
        )

    @staticmethod
    def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
        return {"Fake/return": sum(cast(float, r["return"]) for r in records) / len(records)}

    def _reset_idx(self, ids: torch.Tensor) -> None:
        self.extras["log"] = {"Metrics/return": self.returns[ids].mean().item()}
        # a field of its own, and its own value of a shared one
        records = [
            {"env": i, "return": self.returns[i].item(), "time_s": -1.0, "own": 7}
            for i in ids.tolist()
        ]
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
    # command error i % 3: the longer episodes have the larger errors, and every episode counts once
    assert result["ang_vel_z_tracking_error_radps"] == pytest.approx(1.0)
    metrics = cast("dict[str, float]", result["episode_metrics"])
    assert metrics["Fake/return"] == pytest.approx(9.0)
    # steps 6 and 8 log the restarted 2-step envs' episodes (return 6) along with the counted ones
    assert metrics["Metrics/return"] == pytest.approx(
        (6 * 2 + 9 * 2 + 9 * 4 + 7.5 * 2 + 9 * 2) / 12
    )
    assert metrics["Termination/time_out"] == 1.0


def test_every_episode_gets_a_record_with_the_shared_fields_and_the_envs_own() -> None:
    record = cast(
        "list[dict[str, object]]", rollout(_FakeEnv(6), [_Constant(3.0)], 2)[0]["episodes"]
    )[-1]
    # env 5's second episode: 4 steps at command error 2
    assert record == {
        "env": 5,
        "outcome": "time_out",
        "success": True,
        "fell": False,
        "time_s": -1.0,  # the env's value, not the rollout's 2.0
        "own": 7,
        "return": 12.0,
        "lin_vel_error_mps": pytest.approx(5**0.5),
        "yaw_rate_error_radps": 2.0,
        "distance_m": pytest.approx(2**0.5),  # 2 m along x, the command at 45 degrees
        "energy_per_weight_m": pytest.approx(10 / 9.81),  # 5 W over 2 s
        "foot_slip_m": None,  # no contact sensor
    }


def test_rollout_tells_falls_from_divergence_and_skips_samples_that_are_not_finite() -> None:
    env = _FakeEnv(3)
    base = env.unwrapped
    fell, diverged = torch.tensor([True, True, False]), torch.tensor([True, False, False])
    manager = base.termination_manager
    manager.active_terms = ["stuck", "fell", "diverged"]
    manager.terminated = fell
    manager.get_term = {"stuck": ~fell, "fell": fell, "diverged": diverged}.get
    # env 0's planar velocity is never finite, its yaw rate always is
    velocity = torch.tensor([[math.nan, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    base.scene["robot"].data.root_lin_vel_b = SimpleNamespace(torch=velocity)

    result = rollout(env, [_Constant(1.0)], episodes_per_env=1)[0]
    assert result["termination_rate"] == pytest.approx(2 / 3)
    assert result["fall_rate"] == result["divergence_rate"] == pytest.approx(1 / 3)
    assert result["lin_vel_xy_tracking_error_mps"] == pytest.approx((1 + 5**0.5) / 2)
    assert result["ang_vel_z_tracking_error_radps"] == pytest.approx(1.0)
    records = cast("list[dict[str, float]]", result["episodes"])
    assert [(r["outcome"], r["fell"]) for r in records] == [
        ("diverged", False),
        ("fell", True),
        ("stuck", False),
    ]
    assert math.isnan(records[0]["lin_vel_error_mps"])
    assert [r["yaw_rate_error_radps"] for r in records] == [0.0, 1.0, 2.0]


def test_without_a_fell_term_a_termination_is_a_fall() -> None:
    env = _FakeEnv(3)
    env.unwrapped.termination_manager.terminated = torch.tensor([True, False, False])
    result = rollout(env, [_Constant(1.0)], episodes_per_env=1)[0]
    assert result["fall_rate"] == result["termination_rate"] == pytest.approx(1 / 3)
    records = cast("list[dict[str, object]]", result["episodes"])
    assert [r["fell"] for r in records] == [True, False, False]


def test_of_several_terms_in_one_step_the_outcome_is_the_first_in_the_envs_own_order() -> None:
    def outcomes(**ended_by: list[bool]) -> list[tuple[object, ...]]:
        records = shared_records(ended_by, [False] * len(next(iter(ended_by.values()))), {})
        return [(r["outcome"], r["success"]) for r in records]

    strip = {
        "crossed": [True, False, False, True],
        "fell": [False, True, False, True],
        "veered": [False, False, True, False],
    }
    assert outcomes(**strip) == [
        ("crossed", True),
        ("fell", False),
        ("veered", False),
        ("fell", False),
    ]
    course = {
        "time_out": [True, True, True],
        "done": [True, False, False],
        "fell": [False, True, True],
        "diverged": [False, False, True],
    }
    assert outcomes(**course) == [("done", True), ("fell", False), ("diverged", False)]


class _Student(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_names = ["obs", "history"]

    def forward(self, obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        return obs - history.sum(dim=1)


def test_an_export_runs_on_the_groups_its_inputs_name(tmp_path: Path) -> None:
    torch.jit.script(_Student()).save(tmp_path / "student.pt")
    policy = load_policy(_FakeEnv(2), str(tmp_path / "student.pt"), "cpu")
    obs = TensorDict({"policy": torch.ones(2, 3), "history": torch.ones(2, 4, 3)}, batch_size=[2])
    assert torch.equal(policy(obs), torch.full((2, 3), -3.0))


def test_strip_and_course_keep_the_rma_history_and_the_height_map() -> None:
    for cfg in (StripEnvCfg(), CourseEnvCfg(), G1StripEnvCfg(), G1CourseEnvCfg()):
        groups = {n for n, g in vars(cfg.observations).items() if g is not None}
        assert groups == {"policy", "history", "perception"}
        history = cfg.observations.history  # ty: ignore[missing-attribute]  # added by `Walk`
        assert history.history_length == HISTORY_LENGTH and history.velocity_commands is None


def test_a_checkpoint_gets_the_actor_its_run_trained(tmp_path: Path) -> None:
    # the critic reads a group the env lacks; dump_yaml tags the tuple as Isaac Lab's runs do
    cfg = {
        "actor": {"class_name": "MLPModel", "hidden_dims": (8,)},
        "obs_groups": {"actor": ["policy"], "critic": ["privileged"]},
    }
    dump_yaml(str(tmp_path / "params" / "agent.yaml"), cfg)
    env = _FakeEnv(2)
    trained = MLPModel(env.get_observations(), {"actor": ["policy"]}, "actor", 1, hidden_dims=(8,))
    torch.save({"actor_state_dict": trained.state_dict()}, tmp_path / "model_1.pt")
    policy = load_policy(env, str(tmp_path / "model_1.pt"), "cpu")
    assert torch.equal(policy(env.get_observations()), trained(env.get_observations()))


def test_a_batched_rollout_gives_each_policy_what_it_gets_alone() -> None:
    policies = [_Constant(1.0), _Constant(3.0)]
    alone = [rollout(_FakeEnv(6), [p], episodes_per_env=2)[0] for p in policies]
    # the blocks' env logs differ, so resetting all blocks in one call would mix them
    together = rollout(_FakeEnv(12), policies, episodes_per_env=2)
    assert together == alone
