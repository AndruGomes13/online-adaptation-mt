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
@pytest.mark.parametrize(
    ("robot", "steps", "state", "feet"),
    # the G1's state also holds its feet speeds; it stands only briefly under zero actions
    [("AnymalD", 50, 9 + 3 * 12, slice(4, 8)), ("G1", 10, 9 + 3 * 37 + 2, slice(0, 2))],
)
def test_a_robot_holding_its_default_pose_on_snow_has_its_feet_in_contact(
    robot: str, steps: int, state: int, feet: slice
) -> None:
    task = f"Oamt-Arena-Snow-{robot}-WorldModel"
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    env_cfg.scene.num_envs = 2
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg).unwrapped)
        obs, _ = env.reset()
        actions = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
        with torch.inference_mode():
            for _ in range(steps):
                obs, rewards, *_ = env.step(actions)
                assert torch.isfinite(rewards).all()
        assert obs["state"].shape == (2, state)
        assert obs["goal"].shape == (2, 3)
        # thighs, feet, base; under zero actions the base settles near 0.34 m and the thighs may touch
        labels = obs["labels"].float()
        assert labels[:, feet].eq(1.0).all() and labels[:, -1].eq(0.0).all()
        env.close()
