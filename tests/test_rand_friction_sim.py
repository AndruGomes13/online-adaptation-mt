"""Sim tests of the randomized robot friction; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_rand_friction_sim.py."""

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
from oamt.tasks.mdp import robot_friction
from oamt.tasks.rma import HISTORY_LENGTH


def test_the_robots_friction_is_the_contacts() -> None:
    """On flat ground a push of 0.3 of its weight slides a robot of friction 0.2, not one of 0.4."""
    task = "Oamt-Bench-Rough-RandFriction-AnymalD"
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    env_cfg.scene.num_envs = 8
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.curriculum.terrain_levels = None
    events = env_cfg.events
    events.physics_material.params["static_friction_range"] = (0.2, 0.4)
    events.physics_material.params["dynamic_friction_range"] = (0.4, 0.4)  # capped by the static
    events.push_robot = None
    events.reset_base.params["velocity_range"] = {}
    events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg).unwrapped)
        env.reset()
        mu = cast(robot_friction, env.event_manager.get_term_cfg("physics_material").func).dynamic
        robot = env.scene["robot"]
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(50):
            env.step(actions)
        force = torch.zeros(env.num_envs, 1, 3, device=env.device)
        force[:, 0, 0] = 0.3 * robot.data.body_mass.torch.sum(dim=1) * 9.81
        # as if pushed at the ground, so the robot does not tip over
        torque = torch.zeros_like(force)
        torque[:, 0, 1] = -force[:, 0, 0] * robot.data.root_pos_w.torch[:, 2]
        robot.permanent_wrench_composer.add_forces_and_torques_index(
            forces=force,
            torques=torque,
            body_ids=robot.find_bodies("base")[0],
            is_global=True,
        )
        for _ in range(100):
            env.step(actions)
        speed = robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1)
        resisted = 0.3 - speed / (9.81 * 100 * env.step_dt)  # share of the weight
        mu = mu.clone()
        env.close()
    assert len(mu.unique()) == len(mu)
    assert torch.allclose(resisted, mu.clamp(max=0.3), atol=0.03, rtol=0.0), (mu, resisted)


@pytest.mark.parametrize(("robot", "history_dim"), [("AnymalD", 45), ("G1", 120)])
def test_rma_reads_the_friction_the_solver_has(robot: str, history_dim: int) -> None:
    import warp as wp  # noqa: PLC0415
    from isaaclab_ov import tensor_types as ovphysx_tt  # noqa: PLC0415

    task = f"Oamt-Bench-Rough-RandFriction-Rma-Adapt-{robot}"
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    env_cfg.scene.num_envs = 64
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg).unwrapped)
        env.reset()
        env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
        obs = env.observation_manager.compute()
        factors, scan, history = (
            cast(torch.Tensor, obs[group]) for group in ("env_factors", "height_scan", "history")
        )
        view = env.scene["robot"].root_view
        kind = ovphysx_tt.SHAPE_FRICTION_AND_RESTITUTION  # ty: ignore[possibly-missing-attribute]
        materials = wp.to_torch(view.get_attribute(kind))
        mu = materials[..., :2].to(env.device, copy=True)
        env.close()
    # mass and CoM (4), the height patch (15), friction (2)
    assert factors.shape[1:] == (21,) and scan.shape[1:] == (187,)
    assert history.shape[1:] == (HISTORY_LENGTH, history_dim)
    assert torch.equal(mu, mu[:, :1].expand_as(mu))  # one per robot
    # the static range (0.3, 1.2) maps to [-1, 1]
    assert torch.allclose(factors[:, -2:] * 0.45 + 0.75, mu[:, 0])
    assert mu.min() >= 0.3 and mu.max() <= 1.2 and (mu[..., 1] <= mu[..., 0]).all()
