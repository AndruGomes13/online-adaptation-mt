"""Sim test of the arena paths' runs; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_arena_paths_sim.py."""

import os

import pytest

if os.environ.get("RUN_SIM_TESTS") != "1":
    pytest.skip("sim test; set RUN_SIM_TESTS=1 to run", allow_module_level=True)

from typing import cast

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.arena.path_env import PathEnv

TASK = "Oamt-Arena-Paths-Foam-AnymalD"


def test_a_robot_carried_along_its_path_is_done_twice_and_one_standing_still_is_stuck() -> None:
    # envs 0 and 1: the left square at 0.5 and 1 m/s
    env_cfg, _ = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=["env.commands.base_velocity.timeout_factor=1.0"]
    )
    env_cfg.scene.num_envs = 2
    with launch_simulation(env_cfg, {}):
        env = cast(PathEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        robot, paths = env.scene["robot"], env.command.paths
        actions = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
        runs: dict[int, list[dict[str, object]]] = {0: [], 1: []}
        with torch.inference_mode():  # as `oamt-eval` rolls out
            for _ in range(int(env.max_episode_length)):
                # env 0 moves 10 cm along its path each step of its episode, from the centre again after a reset
                k = int(env.episode_length_buf[0])
                point = paths.points[0, min(5 * k, int(paths.last[0]))]
                pose = robot.data.root_pose_w.torch[:1].clone()
                pose[:, :2] = env.scene.env_origins[0, :2] + point
                robot.write_root_pose_to_sim_index(
                    root_pose=pose, env_ids=torch.tensor([0], device=env.device)
                )
                env.step(actions)
                for record in env.extras["episodes"]:
                    runs[cast(int, record["env"])].append(record)
                if len(runs[0]) >= 2 and runs[1]:
                    break
        first = {e: r[0] for e, r in runs.items()}
        # the second run starts over from the path's start
        for run in runs[0][:2]:
            assert run["outcome"] == "done" and run["path"] == "square_left"
            assert cast(float, run["progress"]) > 0.95
            assert cast(float, run["cross_track_m"]) < 0.05
        assert first[1]["outcome"] == "stuck" and first[1]["speed"] == 1.0
        assert cast(float, first[1]["progress"]) < 0.1
        # the timeout: its nominal time, 12.6 s
        assert cast(float, first[1]["outcome_time_s"]) == pytest.approx(12.6, abs=0.05)
        env.reset()  # `oamt-eval` resets between policies, outside inference mode
        env.close()
