"""Sim test of the Mixed RMA height scans; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_rma_mixed_sim.py."""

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
from oamt.tasks.anymal_d.rma import HISTORY_LENGTH
from oamt.tasks.mdp import LOG_STIFFNESS_OFFSET, RIGID_EQUIVALENT_STIFFNESS
from oamt.terrain.mixed import MixedTerrainImporter

TASK = "Oamt-Bench-Mixed-Rma-Adapt-AnymalD"


def test_mixed_rma_scans_see_compliant_tops() -> None:
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    env_cfg.scene.num_envs = 64
    # the terrain curriculum would move the robots off the tiles assigned below on reset
    env_cfg.curriculum.terrain_levels = None
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        terrain = cast(MixedTerrainImporter, env.scene.terrain)
        assert terrain.terrain_origins is not None
        tiles = torch.tensor(terrain.compliant_tiles, device=env.device)
        assigned = tiles[torch.arange(env.num_envs, device=env.device) % len(tiles)]
        rows, cols = assigned[:, :2].long().T
        terrain.terrain_levels[:], terrain.terrain_types[:] = rows, cols
        terrain.env_origins[:] = terrain.terrain_origins[rows, cols]
        assert torch.equal(terrain.stiffness_at(terrain.env_origins), assigned[:, 2])
        env.reset()
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(10):
            env.step(actions)

        obs = env.observation_manager.compute()
        factors, scan, history = (
            cast(torch.Tensor, obs[group]) for group in ("env_factors", "height_scan", "history")
        )
        k = torch.where(
            assigned[:, 2] > 0, assigned[:, 2], RIGID_EQUIVALENT_STIFFNESS
        )  # a level can be rigid
        log_k = (torch.log10(k) - LOG_STIFFNESS_OFFSET).unsqueeze(1).expand(-1, 4)
        assert torch.allclose(factors[:, :4], log_k)  # the tile under each foot
        patch = factors[:, 2 * 4 + 4 :]  # after 2 ground values x 4 feet and 4 body values
        assert patch.shape[-1] == 15 and scan.shape[-1] == 187
        for heights in (patch, scan):
            # scan = sensor_z - hit_z - 0.5: a ray through to the plane 2 m below clips to +1
            assert (heights < 0.9).all()
            assert (heights.max(dim=1).values - heights.min(dim=1).values < 0.05).all()  # flat tile
        assert history.shape[1:] == (HISTORY_LENGTH, 45)
        assert torch.isfinite(factors).all()

        env.close()
