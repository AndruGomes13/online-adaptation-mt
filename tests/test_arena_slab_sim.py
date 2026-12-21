"""Sim test of the arena's rigid slab; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_arena_slab_sim.py."""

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
from oamt.effort import FootSlip
from oamt.newton_sim import newton_backend
from oamt.terrain.mujoco_contacts import SLIPPERY, SLIPPERY_FRICTION_GAIN

TASK = "Oamt-Arena-Tracking-Ice-AnymalD"


@pytest.mark.parametrize(
    ("physics", "friction"),
    # Newton's sliding contact is exact on ice only (`oamt.terrain.mujoco_contacts.SLIPPERY`)
    [("ovphysx", 0.3), ("newton_mjwarp", 0.1)],
)
def test_a_sliding_robot_brakes_at_the_slabs_friction(physics: str, friction: float) -> None:
    env_cfg, _ = resolve_task_config(
        TASK,
        "rsl_rl_cfg_entry_point",
        overrides=[f"physics={physics}", f"env.arena.friction={friction}"],
    )
    env_cfg.scene.num_envs = 4
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        robot, slip = env.scene["robot"], FootSlip(env)
        actions = torch.zeros(4, env.action_manager.total_action_dim, device=env.device)
        with torch.inference_mode():
            for _ in range(40):  # it drops onto the slab and settles
                env.step(actions)
            assert (slip() < 0.2).all()  # on ice the legs still spread a little
            velocity = robot.data.root_vel_w.torch.clone()
            velocity[:, 0] += 2.0
            robot.write_root_velocity_to_sim_index(root_velocity=velocity)
            for _ in range(5):
                env.step(actions)
            before = robot.data.root_lin_vel_w.torch[:, 0].clone()
            assert (slip() > 0.5 * before).all()  # the feet chatter, so not all four are loaded
            for _ in range(15):
                env.step(actions)
            braking = (before - robot.data.root_lin_vel_w.torch[:, 0]) / (15 * env.step_dt)
        torch.testing.assert_close(
            braking, torch.full_like(braking, friction * 9.81), rtol=0.1, atol=0.0
        )
        env.close()


@pytest.mark.parametrize("friction", [0.1, 0.6])
def test_newton_gives_the_low_friction_gain_to_slippery_slabs_only(friction: float) -> None:
    env_cfg, _ = resolve_task_config(
        TASK,
        "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", f"env.arena.friction={friction}"],
    )
    env_cfg.scene.num_envs = 1
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        model = newton_backend().model
        assert model is not None
        gains = model.shape_material_kf.numpy()
        slab = [gains[i] for i, label in enumerate(model.shape_label) if "_ice/" in label]
        robot = [gains[i] for i, label in enumerate(model.shape_label) if "/Robot/" in label]
        env.close()
    assert slab
    # above `SLIPPERY`, the default that the robot keeps
    expected = SLIPPERY_FRICTION_GAIN if friction < SLIPPERY else robot[0]
    assert all(gain == pytest.approx(expected) for gain in slab)
