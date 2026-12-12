"""Sim test of PhysX's contacts on the strip; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_contact_band_sim.py.

OVPhysX reads Newton's contact margin as its rest offset and margin + gap as its contact offset. With the strip's
margin and no gap, PhysX starts a contact only 0.1 mm ahead of its rest distance, and PhysX-trained policies stall
where the ice slab meets the exit runway (`oamt.sand.mpm.collision_props`).
"""

import os

import pytest

if os.environ.get("RUN_SIM_TESTS") != "1":
    pytest.skip("sim test; set RUN_SIM_TESTS=1 to run", allow_module_level=True)

from typing import cast

import gymnasium as gym
import torch
import warp as wp
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_ov import tensor_types as tt
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.grounds.ice import IceCfg
from oamt.sand.mpm import PHYSX_CONTACT_BAND
from oamt.tasks import material_task

TASK = material_task("ice", long=True)


def test_physx_starts_a_contact_a_band_ahead_of_its_rest_distance() -> None:
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    env_cfg.scene.num_envs = 1
    margin = IceCfg().contact_margin
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        offsets = {"robot": (tt.CONTACT_OFFSET, tt.REST_OFFSET)}
        offsets |= {
            name: (tt.RIGID_BODY_CONTACT_OFFSET, tt.RIGID_BODY_REST_OFFSET)
            for name in ("ground_approach", "pit_ice", "ground_exit")
        }
        read = {
            name: [
                wp.to_torch(env.scene[name].root_view.get_attribute(t)).flatten().cpu()
                for t in types
            ]
            for name, types in offsets.items()
        }
        env.close()
    for name, (contact, rest) in read.items():
        assert torch.allclose(rest, torch.tensor(margin), atol=1e-6), (
            f"{name}: rest offsets {rest.tolist()}"
        )
        band = (contact - rest).min().item()
        assert band >= PHYSX_CONTACT_BAND - 1e-6, (
            f"{name}: contact offset {band * 1000:.2f} mm past rest"
        )
