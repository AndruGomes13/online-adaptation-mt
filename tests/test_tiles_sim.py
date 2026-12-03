"""Sim smoke test of the compliant tile ground; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_tiles_sim.py."""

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
from oamt.terrain.tiles import TileTerrainImporter

TASK = "Oamt-Bench-Compliant-AnymalD"


def test_dr_tiles() -> None:
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    env_cfg.scene.num_envs = 16
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        terrain, robot = env.scene.terrain, env.scene["robot"]
        assert isinstance(terrain, TileTerrainImporter)
        num_levels = len(terrain.cfg.stiffness)

        assert len(terrain.terrain_prim_paths) == terrain.cfg.num_rows * terrain.cfg.num_cols
        levels = terrain.tile_level[terrain.terrain_levels, terrain.terrain_types]
        assert (
            torch.bincount(levels, minlength=num_levels).tolist() == [16 // num_levels] * num_levels
        )

        env.reset()
        assert torch.equal(
            terrain.stiffness_at(robot.data.root_pos_w.torch), terrain.spawn_stiffness
        )

        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(50):
            env.step(actions)
        assert torch.isfinite(robot.data.root_pos_w.torch).all()
        assert (robot.data.root_pos_w.torch[:, 2] > 0.2).all()  # nobody fell through the ground

        terrain.pin_envs_to_level(None, 0)
        env.reset()
        assert (terrain.stiffness_at(robot.data.root_pos_w.torch) == terrain.cfg.stiffness[0]).all()
        env.close()
