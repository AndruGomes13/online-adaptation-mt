"""Sim test of the course's episode records; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_course_sim.py."""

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
from oamt.course.course_env import CourseEnv

TASK = "Oamt-Course-AnymalD"


def test_a_robot_past_the_finish_is_done_and_one_standing_still_times_out_blocked() -> None:
    env_cfg, _ = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=["env.course.grounds=['foam','ice']"]
    )
    env_cfg.scene.num_envs = 2
    env_cfg.course.max_time = 2.0
    with launch_simulation(env_cfg, {}):
        env = cast(CourseEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        course, robot = env.cfg.course, env.scene["robot"]
        actions = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
        env.step(actions)
        pose = robot.data.root_pose_w.torch[:1].clone()
        pose[:, 0] = env.scene.env_origins[0, 0] + course.length + course.finish_margin + 0.1
        robot.write_root_pose_to_sim_index(
            root_pose=pose, env_ids=torch.tensor([0], device=env.device)
        )
        records = []
        with torch.inference_mode():  # as `oamt-eval` rolls out
            for _ in range(int(env.max_episode_length)):
                env.step(actions)
                records += env.extras["episodes"]
        first = {cast(int, r["env"]): r for r in reversed(records)}
        assert first[0]["outcome"] == "done" and first[0]["pits_cleared"] == 2
        assert first[0]["progress_m"] == pytest.approx(course.length)
        assert first[1]["outcome"] == "time_out" and first[1]["blocked_by"] == "foam"
        assert first[1]["progress_m"] == 0.0
        env.reset()  # `oamt-eval` resets between policies, outside inference mode
        env.close()
