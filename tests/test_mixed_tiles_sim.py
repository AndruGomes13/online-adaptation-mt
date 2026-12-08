"""Sim test of the Mixed per-tile task; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_mixed_tiles_sim.py."""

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
from oamt.mixed_tiles.env import COMMANDS
from oamt.mixed_tiles.tiles_env import TilesEnv
from oamt.terrain.mixed import MixedTerrainImporter

TASK = "Oamt-Bench-Mixed-Tiles-AnymalD"


def test_every_robot_walks_its_command_on_its_tile_and_reports_one_episode() -> None:
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    with launch_simulation(env_cfg, {}):
        env = cast(TilesEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        terrain = cast(MixedTerrainImporter, env.scene.terrain)
        assert terrain.terrain_origins is not None
        env.reset()
        rows, cols = [
            torch.tensor([t[k] for t in env.tiles], device=env.device) for k in ("row", "col")
        ]
        assert torch.equal(env.scene.env_origins, terrain.terrain_origins[rows, cols])
        expected = torch.tensor(COMMANDS, device=env.device).repeat(
            env.num_envs // len(COMMANDS), 1
        )
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        records = []
        for _ in range(int(env.max_episode_length)):
            env.step(actions)
            assert torch.equal(env.command_manager.get_command("base_velocity"), expected)
            records += env.extras["episodes"]
        # standing still, every robot times out once, at the last step
        assert sorted(cast(int, r["env"]) for r in records) == list(range(env.num_envs))
        assert {r["group"] for r in records} >= {"compliant rigid", "pyramid_stairs"}
        env.close()
