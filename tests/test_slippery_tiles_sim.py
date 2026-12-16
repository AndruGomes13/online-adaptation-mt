"""Sim test of the Mixed ground's friction; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_slippery_tiles_sim.py.

A robot standing on a rigid flat tile, pushed sideways on its base with a constant force, comes to rest while the
force is below the contact's friction times its weight; above it the robot slides, gaining (push - friction) g of
speed per second. That friction is the robot's own on a plain tile and the lower of the robot's and the tile's on a
slippery one (`slippery_material`). On Newton the slippery tile's own friction wins by geom
priority, and MuJoCo takes the larger of the robot's and a plain tile's 1.0.
"""

import os

import pytest

if os.environ.get("RUN_SIM_TESTS") != "1":
    pytest.skip("sim test; set RUN_SIM_TESTS=1 to run", allow_module_level=True)

import math
from typing import cast

import gymnasium as gym
import isaaclab.sim as sim_utils
import torch
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.tasks.mdp import robot_friction, write_robot_friction
from oamt.terrain.mixed import MixedTerrainImporter, MixedTerrainImporterCfg

TASK = "Oamt-Bench-Mixed-AnymalD"
G1_TASK = "Oamt-Bench-Mixed-G1"
TILE_FRICTION = 0.3
# (slippery tile, robot friction, push / weight, push heading [deg], the contact's friction on PhysX, on Newton)
CASES = [
    (False, 0.5, 0.3, 0, 0.5, 1.0),  # holds
    # holds; their product, 0.15, would not, nor a pyramidal cone (|fx| + |fy| <= mu), 0.21 at 45 deg
    (True, 0.5, 0.22, 45, 0.3, 0.3),
    (True, 0.5, 0.4, 0, 0.3, 0.3),  # slides
    (False, 0.2, 0.3, 0, 0.2, 1.0),  # slides on PhysX: the robot's own friction was written
]
SETTLE_STEPS, PUSH_STEPS = 25, 100  # 0.5 s, 2 s
CREEP_STEPS = 25  # the last 0.5 s of the push


@pytest.mark.parametrize("physics", ["ovphysx", "newton_mjwarp"])
def test_slippery_tiles_cap_the_robots_friction(physics: str) -> None:
    env_cfg, _ = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}"]
    )
    env_cfg.scene.num_envs = len(CASES)
    terrain_cfg = cast(MixedTerrainImporterCfg, env_cfg.scene.terrain)
    terrain_cfg.stiffness, terrain_cfg.damping = [0.0], [0.0]  # every flat tile rigid
    terrain_cfg.friction = [TILE_FRICTION]
    env_cfg.curriculum.terrain_levels = None
    events = env_cfg.events
    events.push_robot = events.base_external_force_torque = events.add_base_mass = None
    events.base_com = None
    events.reset_base.params["pose_range"] = {}
    events.reset_base.params["velocity_range"] = {}
    events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.episode_length_s = 100.0
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        terrain = cast(MixedTerrainImporter, env.scene.terrain)
        assert terrain.terrain_origins is not None
        slippery = [
            (i, j) for i, j, _ in terrain.compliant_tiles if terrain.tile_friction[i, j] < math.inf
        ]
        plain = [
            (i, j) for i, j, _ in terrain.compliant_tiles if terrain.tile_friction[i, j] == math.inf
        ]
        tiles = [slippery[0] if s else plain[0] for s, *_ in CASES]
        rows, cols = (torch.tensor(t, device=env.device) for t in zip(*tiles, strict=True))
        terrain.env_origins[:] = terrain.terrain_origins[rows, cols]
        assert terrain.friction_at(terrain.env_origins).tolist() == pytest.approx(
            [TILE_FRICTION if s else math.inf for s, *_ in CASES]
        )

        friction = cast(robot_friction, env.event_manager.get_term_cfg("physics_material").func)
        mu = torch.tensor([c[1] for c in CASES], device=env.device)
        friction.static[:], friction.dynamic[:] = mu, mu
        write_robot_friction(
            env, friction.robot, torch.arange(env.num_envs, device=env.device), mu, mu
        )
        env.reset()
        robot = friction.robot
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(SETTLE_STEPS):
            env.step(actions)
        weight = robot.data.body_mass.torch.sum(dim=1) * 9.81
        push = torch.tensor([c[2] for c in CASES], device=env.device) * weight
        heading = torch.tensor([math.radians(c[3]) for c in CASES], device=env.device)
        force = torch.zeros(env.num_envs, 1, 3, device=env.device)
        force[:, 0, 0], force[:, 0, 1] = push * heading.cos(), push * heading.sin()
        base = robot.find_bodies("base")[0]
        robot.permanent_wrench_composer.add_forces_and_torques_index(
            forces=force, torques=torch.zeros_like(force), body_ids=base, is_global=True
        )
        feet = robot.find_bodies(".*FOOT")[0]
        for _ in range(PUSH_STEPS - CREEP_STEPS):
            env.step(actions)
        before = robot.data.body_pos_w.torch[:, feet, :2].clone()
        for _ in range(CREEP_STEPS):
            env.step(actions)
        moved = robot.data.body_pos_w.torch[:, feet, :2] - before
        creeps = moved.norm(dim=-1).amax(dim=1).tolist()
        steps = env.episode_length_buf.tolist()
        speeds = robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1).tolist()
        duration = PUSH_STEPS * env.step_dt
        env.close()
    # a robot that fell was reset and stands still again
    assert steps == [SETTLE_STEPS + PUSH_STEPS] * len(CASES)
    for (tile_slippery, mu_robot, push, _, *contact), speed, creep in zip(
        CASES, speeds, creeps, strict=True
    ):
        mu = contact[physics != "ovphysx"]
        case = f"slippery={tile_slippery} robot={mu_robot} push={push}: {speed:.2f} m/s, {1e3 * creep:.1f} mm"
        if push < mu:
            assert creep < 3e-3, case
        else:
            assert speed == pytest.approx((push - mu) * 9.81 * duration, rel=0.15), case


@pytest.mark.parametrize("task", [TASK, G1_TASK])
def test_robot_shapes_take_the_scene_material(task: str) -> None:
    """No collision shape of the robot binds a physics material, so all take the scene's "min" default."""
    from pxr import Usd, UsdPhysics, UsdShade  # noqa: PLC0415  # loads USD, which must wait for the simulation

    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    env_cfg.scene.num_envs = 1
    with launch_simulation(env_cfg, {}):
        env = gym.make(task, cfg=env_cfg)
        robot = sim_utils.get_current_stage().GetPrimAtPath("/World/envs/env_0/Robot")
        shapes = [
            prim
            for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
            if prim.HasAPI(UsdPhysics.CollisionAPI)
        ]
        bound = [
            str(prim.GetPath())
            for prim in shapes
            # pxr's stubs type the (material, relationship) pair as None
            if (material := UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0])  # ty: ignore[not-subscriptable]
            and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI)
        ]
        env.close()
    assert shapes
    assert not bound
