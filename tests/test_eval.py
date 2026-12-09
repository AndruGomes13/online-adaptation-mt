"""`oamt-eval`: means of the episode log over finished episodes, exported policies, and the RMA history on the strip."""

import math
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from oamt.cli.eval import EpisodeMeans, ExportedPolicy, _is_torchscript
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
