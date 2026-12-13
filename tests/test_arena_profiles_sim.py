"""Sim test of the arena tracking profiles; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_arena_profiles_sim.py."""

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
from oamt.arena.profile_env import ProfileEnv
from oamt.arena.profiles import PROFILES, RESPONSE_CAP

TASK = "Oamt-Arena-Tracking-Foam-AnymalD"


def test_a_robot_standing_still_runs_every_profile_to_its_end_and_tracks_none() -> None:
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=[])
    env_cfg.scene.num_envs = len(PROFILES)
    with launch_simulation(env_cfg, {}):
        env = cast(ProfileEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        # holding the default joint positions
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        first: dict[int, dict[str, object]] = {}
        with torch.inference_mode():  # as `oamt-eval` rolls out
            while len(first) < env.num_envs:
                env.step(actions)
                for record in env.extras["episodes"]:
                    first.setdefault(cast(int, record["env"]), record)
        for i, name in enumerate(PROFILES):
            assert first[i]["profile"] == name and first[i]["outcome"] == "done"
            assert first[i]["outcome_time_s"] == pytest.approx(PROFILES[name].duration, abs=0.03)
        segments = cast(list[dict[str, object]], first[0]["segments"])  # turning in place
        for segment in segments[1:]:
            yaw_rate = cast(list[float], segment["command"])[2]
            assert segment["yaw_rate_error_radps"] == pytest.approx(-yaw_rate, abs=0.05)
            assert cast(float, segment["speed_error_mps"]) < 0.05
            assert segment["response_s"] == pytest.approx(RESPONSE_CAP)  # never
        env.reset()  # `oamt-eval` resets between policies, outside inference mode
        env.close()
