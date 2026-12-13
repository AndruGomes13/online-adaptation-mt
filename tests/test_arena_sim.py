"""Sim test of the arena's world-model variant; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_arena_sim.py."""

import os

import pytest

if os.environ.get("RUN_SIM_TESTS") != "1":
    pytest.skip("sim test; set RUN_SIM_TESTS=1 to run", allow_module_level=True)

from typing import cast

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401

# snow: the soil's own foot sensor beside the contact sensor, both on Newton
TASK = "Oamt-Arena-Snow-AnymalD-WorldModel"


def test_a_robot_holding_its_default_pose_on_snow_has_its_feet_in_contact() -> None:
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=[])
    env_cfg.scene.num_envs = 2
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        obs, _ = env.reset()
        actions = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
        with torch.inference_mode():
            for _ in range(50):
                obs, rewards, *_ = env.step(actions)
        assert obs["state"].shape == (2, 9 + 3 * 12)
        assert obs["goal"].shape == (2, 3)
        # thighs, feet, base; under zero actions the base settles near 0.34 m and the thighs may touch
        labels = obs["labels"].float()
        assert labels[:, 4:8].eq(1.0).all() and labels[:, 8].eq(0.0).all()
        assert torch.isfinite(rewards).all()
        env.close()
