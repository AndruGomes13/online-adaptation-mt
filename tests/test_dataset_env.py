"""Recorded episodes stay apart: the recorder writes one file per episode, and the replay never steps across one."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from oamt.cli.rwm import split_episodes
from oamt.rwm.env.dataset_env import DatasetEnv

NUM_ACTIONS = 1  # columns: state 9 + 3 x 1, action 1, labels (one foot, the termination)


class RowTask:
    """Reads a row's first state column back as the policy observation."""

    num_labels = 2

    def __init__(
        self, env: object, device: str, num_feet: int, num_undesired_contacts: int
    ) -> None:
        self.representation = SimpleNamespace(increment_dim=12, unflatten=lambda flat: flat)
        self.command_low = self.command_high = torch.zeros(3)

    def actor_obs(self, state: torch.Tensor, *_: object) -> TensorDict:
        return TensorDict({"policy": state[:, :1]}, batch_size=state.shape[:1])


def _episode(first: int, length: int) -> np.ndarray:
    """Rows numbered from `first` in the first state column; the last column is the termination label."""
    rows = np.zeros((length, 12 + NUM_ACTIONS + RowTask.num_labels), np.float32)
    rows[:, 0] = np.arange(first, first + length)
    return rows


def _dataset_env(tmp_path: Path, episodes: list[np.ndarray], num_envs: int) -> DatasetEnv:
    for index, rows in enumerate(episodes):
        np.savetxt(tmp_path / f"state_action_data_0_{index:04d}.csv", rows, delimiter=",")
    env_cfg = SimpleNamespace(observations=SimpleNamespace(state=SimpleNamespace()))
    task_cfg = {"class_name": RowTask, "num_feet": 1, "num_undesired_contacts": 0}
    agent_cfg = SimpleNamespace(algorithm=SimpleNamespace(task_cfg=task_cfg))
    return DatasetEnv(env_cfg, agent_cfg, str(tmp_path), num_envs)


def test_the_recorder_cuts_after_each_reset_and_drops_a_diverged_state() -> None:
    rows = np.array([0, 1, 2, 3, np.nan, 5])[:, None]
    ends = np.array([False, True, False, False, True, True])
    assert [part[:, 0].tolist() for part in split_episodes(rows, ends)] == [[0, 1], [2, 3], [5]]


def test_replay_skips_gaps_in_a_recording(tmp_path: Path) -> None:
    rows = _episode(0, 8)
    rows[[0, 3, 4, 7], 0] = [np.nan, np.inf, -np.inf, np.nan]
    parts = split_episodes(rows, np.zeros(len(rows), dtype=bool))
    env = _dataset_env(tmp_path, parts, num_envs=1)
    assert _walk(env, 4)[0] == [(1, 2, "time-out"), (5, 6, "time-out")] * 2


def _walk(env: DatasetEnv, num_steps: int) -> list[list[tuple[int, int, str]]]:
    """(row the transition starts from, row it ends at, how it ends) per env and step."""
    walks = [[] for _ in range(env.num_envs)]
    obs = env.get_observations()
    for _ in range(num_steps):
        starts = obs["policy"][:, 0].tolist()
        obs, _, dones, extras = env.step(torch.zeros(env.num_envs, NUM_ACTIONS))
        ends = extras["final_obs"]["policy"][:, 0].tolist()
        for i, walk in enumerate(walks):
            outcome = "time-out" if extras["time_outs"][i] else "fall" if dones[i] else ""
            walk.append((int(starts[i]), int(ends[i]), outcome))
    return walks


def test_the_replay_ends_episodes_at_falls_file_ends_and_segment_ends(tmp_path: Path) -> None:
    # rows 0-6 with a fall at 2 | 10, one row | 20-24; two segments of 6 rows: 0-5 and 6, 10, 20-23
    falling = _episode(0, 7)
    falling[2, -1] = 1.0
    env = _dataset_env(tmp_path, [falling, _episode(10, 1), _episode(20, 5)], num_envs=2)
    first, second = _walk(env, 6)
    assert first == [
        (0, 1, ""),
        (1, 2, "fall"),  # mid-file
        (3, 4, ""),
        (4, 5, "time-out"),  # the segment's end, mid-file
        (0, 1, ""),
        (1, 2, "fall"),
    ]
    # the segment starts on a file's last row and a one-row file, which no transition starts from
    assert second == [
        (20, 21, ""),
        (21, 22, ""),
        (22, 23, "time-out"),  # the segment's end, mid-file
        (20, 21, ""),
        (21, 22, ""),
        (22, 23, "time-out"),
    ]
