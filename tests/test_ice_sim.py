"""Sim test of the ice under a sliding robot; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_ice_sim.py.

The robot stands on the long strip's ice in its default pose, pushed forward on its base with a constant force.
Below the ice's friction times its weight it comes to rest; above it, it slides, gaining (push - friction) g of
speed per second, with its feet on the ice. MuJoCo's convex contact lifts a sliding foot at about mu times its slip
speed: with Newton's default friction gain the feet are off this ice for 40% of the steps at 4 m/s, on PhysX for
none (`oamt.terrain.mujoco_contacts.slippery_shapes_like_physx`).
"""

import os

import pytest

if os.environ.get("RUN_SIM_TESTS") != "1":
    pytest.skip("sim test; set RUN_SIM_TESTS=1 to run", allow_module_level=True)

from typing import cast

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.grounds.base import GroundsTerm
from oamt.tasks import material_task

TASK = material_task("ice", long=True)
ICE_FRICTION = 0.1  # the ice's own
PUSHES = [0.08, 0.3]  # push / weight per env: holds, slides to about 4 m/s
SETTLE_STEPS, PUSH_STEPS = 25, 100  # 0.5 s, 2 s


@pytest.mark.parametrize("physics", ["ovphysx", "newton_mjwarp"])
def test_a_robot_sliding_on_the_ice_keeps_its_feet_on_it(
    physics: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_cfg, _ = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}", "env.strip.spawn_gap=-1.0"]
    )
    env_cfg.scene.num_envs = len(PUSHES)
    env_cfg.scene.contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_FOOT", history_length=4
    )
    events = env_cfg.events
    if hasattr(events, "physics_material"):
        events.physics_material = None  # the robot keeps its spawned friction, above the ice's
    events.reset_base.params["pose_range"] = {}
    events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    push: dict[str, object] = {}
    grounds_call = GroundsTerm.__call__

    def call_then_push(self: GroundsTerm, *args: object, **params: object) -> None:
        grounds_call(self, *args, **params)  # it clears the permanent wrench: push after it
        if push:
            self.robot.permanent_wrench_composer.add_forces_and_torques_index(**push)

    monkeypatch.setattr(GroundsTerm, "__call__", call_then_push)
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        robot, sensor = env.scene["robot"], env.scene["contact_forces"]
        feet = sensor.find_bodies(".*FOOT")[0]
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(SETTLE_STEPS):
            env.step(actions)
        weight = robot.data.body_mass.torch.sum(dim=1) * 9.81
        force = torch.zeros(env.num_envs, 1, 3, device=env.device)
        force[:, 0, 0] = torch.tensor(PUSHES, device=env.device) * weight
        push.update(
            forces=force,
            torques=torch.zeros_like(force),
            body_ids=robot.find_bodies("base")[0],
            is_global=True,
        )
        lifted = torch.zeros(env.num_envs, device=env.device)
        for _ in range(PUSH_STEPS):
            env.step(actions)
            normal = sensor.data.net_forces_w_history.torch[:, :, feet, 2]  # every physics step
            lifted += (normal < 1.0).float().mean(dim=(1, 2))
        speeds = robot.data.root_lin_vel_w.torch[:, 0].tolist()
        lifted = (lifted / PUSH_STEPS).tolist()
        duration = PUSH_STEPS * env.step_dt
        env.close()
    hold, slide = 0, 1
    assert speeds[hold] < 0.05, f"push {PUSHES[hold]}: {speeds[hold]:.2f} m/s"
    expected = (PUSHES[slide] - ICE_FRICTION) * 9.81 * duration
    assert speeds[slide] == pytest.approx(expected, rel=0.1), f"{speeds[slide]:.2f} m/s"
    assert lifted[slide] < 0.05, f"the feet are off the ice for {lifted[slide]:.0%} of the steps"
