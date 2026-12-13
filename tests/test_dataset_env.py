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


def _episode(first: int, length: int, fall: bool = False) -> np.ndarray:
    """Rows numbered from `first` in the first state column; with `fall`, the last sets the termination label."""
    rows = np.zeros((length, 12 + NUM_ACTIONS + RowTask.num_labels), np.float32)
    rows[:, 0] = np.arange(first, first + length)
    rows[-1, -1] = float(fall)
    return rows


def _dataset_env(tmp_path: Path, episodes: list[np.ndarray], num_envs: int) -> DatasetEnv:
    for index, rows in enumerate(episodes):
        np.savetxt(tmp_path / f"state_action_data_0_{index:04d}.csv", rows, delimiter=",")
    env_cfg = SimpleNamespace(observations=SimpleNamespace(state=SimpleNamespace()))
    task_cfg = {"class_name": RowTask, "num_feet": 1, "num_undesired_contacts": 0}
    agent_cfg = SimpleNamespace(algorithm=SimpleNamespace(task_cfg=task_cfg))
    return DatasetEnv(env_cfg, agent_cfg, str(tmp_path), num_envs)


def test_the_recorder_cuts_after_each_reset() -> None:
    rows = np.arange(6)[:, None]
    ends = np.array([False, True, False, False, True, True])
    assert [part[:, 0].tolist() for part in split_episodes(rows, ends)] == [[0, 1], [2, 3, 4], [5]]


def _walk(env: DatasetEnv, num_steps: int) -> list[tuple[int, int, bool]]:
    """(row the transition starts from, row it ends at, done) of env 0 for each step."""
    steps = []
    obs = env.get_observations()
    for _ in range(num_steps):
        start = int(obs["policy"][0, 0])
        obs, _, dones, extras = env.step(torch.zeros(env.num_envs, NUM_ACTIONS))
        steps.append((start, int(extras["final_obs"]["policy"][0, 0]), bool(dones[0])))
    return steps


def test_the_replay_ends_an_episode_at_each_file_and_fall_and_moves_on_to_the_next(
    tmp_path: Path,
) -> None:
    # rows 0-2 | 10-13, the last a fall | 20-24, one segment of 12 rows
    episodes = [_episode(0, 3), _episode(10, 4, fall=True), _episode(20, 5)]
    env = _dataset_env(tmp_path, episodes, num_envs=1)
    assert _walk(env, 11) == [
        (0, 1, False),
        (1, 2, True),  # the file's end
        (10, 11, False),
        (11, 12, False),
        (12, 13, True),  # the fall
        (20, 21, False),
        (21, 22, False),
        (22, 23, False),
        (23, 24, True),  # the segment's end
        (0, 1, False),
        (1, 2, True),
    ]
