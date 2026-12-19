"""Sim tests of the tiles tasks; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_tiles_sim.py."""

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
from oamt.tiles.env import FRICTIONS, STIFFNESSES
from oamt.tiles.tiles_env import TilesEnv

SETTLE_STEPS = 250  # 5 s: the legs splay first
PUSH_STEPS, TIMED_STEPS = 75, 25  # 1.5 s, the last 0.5 s of it measured
# per friction column: a push (share of the weight) that the block holds, and one it lets slide
HOLDS = [0.35, 0.35, 0.35, 0.2]
SLIDES = [0.65, 0.65, 0.5, 0.4]


@pytest.mark.parametrize(
    ("task", "physics"),
    [
        ("Oamt-RoughTiles-AnymalD", "ovphysx"),
        ("Oamt-RoughTiles-AnymalD", "newton_mjwarp"),
        ("Oamt-BlockTiles-G1", "newton_mjwarp"),
    ],
)
def test_robots_get_their_tile_and_command_and_report_one_episode(task: str, physics: str) -> None:
    env_cfg, _ = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}"]
    )
    with launch_simulation(env_cfg, {}):
        env = cast(TilesEnv, gym.make(task, cfg=env_cfg).unwrapped)
        terrain = env.scene.terrain
        assert terrain is not None and terrain.terrain_origins is not None
        env.reset()
        rows, cols = [
            torch.tensor([t[k] for t in env.tiles], device=env.device) for k in ("row", "col")
        ]
        assert torch.equal(env.scene.env_origins, terrain.terrain_origins[rows, cols])
        commands = env.cfg.tile_commands
        expected = torch.tensor(commands, device=env.device).repeat(
            env.num_envs // len(commands), 1
        )
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        records = []
        robot = env.scene["robot"]
        totals = torch.zeros(env.num_envs, 2, device=env.device)
        counts = torch.zeros_like(totals)
        for _ in range(int(env.max_episode_length)):
            errors = torch.stack(
                (
                    (robot.data.root_lin_vel_b.torch[:, :2] - expected[:, :2]).norm(dim=1),
                    (robot.data.root_ang_vel_b.torch[:, 2] - expected[:, 2]).abs(),
                ),
                dim=1,
            )
            finite = errors.isfinite()
            totals += errors.masked_fill(~finite, 0)
            counts += finite
            env.step(actions)
            assert torch.equal(env.command_manager.get_command("base_velocity"), expected)
            step_records = env.extras["episodes"]
            if step_records:
                ids = [record["env"] for record in step_records]
                means = (totals[ids] / counts[ids]).tolist()
                for record, (lin, yaw) in zip(step_records, means, strict=True):
                    assert record["lin_vel_err"] == pytest.approx(lin, nan_ok=True)
                    assert record["yaw_rate_err"] == pytest.approx(yaw, nan_ok=True)
                totals[ids] = 0
                counts[ids] = 0
                records += step_records
        assert {cast(int, r["env"]) for r in records} == set(range(env.num_envs))
        env.close()


@pytest.mark.parametrize("physics", ["ovphysx", "newton_mjwarp"])
def test_blocks_decide_friction_and_sinkage(physics: str) -> None:
    """A standing robot sinks by its load over the stiffness; pushed, it holds or gains (push - mu) g per second."""
    task = "Oamt-BlockTiles-AnymalD"
    env_cfg, _ = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}"]
    )
    env_cfg.episode_length_s = 100.0
    with launch_simulation(env_cfg, {}):
        env = cast(TilesEnv, gym.make(task, cfg=env_cfg).unwrapped)
        env.reset()
        robot = env.scene["robot"]
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(SETTLE_STEPS):
            env.step(actions)
        feet = robot.find_bodies(".*FOOT")[0]
        grid = (len(STIFFNESSES), len(HOLDS), len(env.cfg.tile_commands))
        weight = robot.data.body_mass.torch.sum(dim=1) * 9.81
        height = robot.data.body_pos_w.torch[:, feet, 2].mean(dim=1).view(grid)
        sink = (height[-1] - height[1]).mean().item()

        push = torch.zeros(grid, device=env.device)  # on the rigid blocks, the last row
        push[-1, :, 0] = torch.tensor(HOLDS)
        push[-1, :, 1] = torch.tensor(SLIDES)
        force = torch.zeros(env.num_envs, 1, 3, device=env.device)
        force[:, 0, 0] = push.flatten() * weight
        # as if pushed at the ground, so the robot does not tip over
        torque = torch.zeros_like(force)
        torque[:, 0, 1] = -force[:, 0, 0] * robot.data.root_pos_w.torch[:, 2]
        robot.permanent_wrench_composer.add_forces_and_torques_index(
            forces=force,
            torques=torque,
            body_ids=robot.find_bodies("base")[0],
            is_global=True,
        )
        for _ in range(PUSH_STEPS - TIMED_STEPS):
            env.step(actions)
        before = robot.data.body_pos_w.torch[:, feet, :2].clone()
        speed = robot.data.root_lin_vel_w.torch[:, 0].clone()
        for _ in range(TIMED_STEPS):
            env.step(actions)
        moved = (robot.data.body_pos_w.torch[:, feet, :2] - before).norm(dim=-1).amax(dim=1)
        creep = moved.view(grid)[-1, :, 0].tolist()
        gained = (robot.data.root_lin_vel_w.torch[:, 0] - speed).view(grid)[-1, :, 1].tolist()
        steps = env.episode_length_buf.unique().tolist()
        load, duration = (weight.mean() / 4).item(), TIMED_STEPS * env.step_dt
        env.close()
    assert steps == [SETTLE_STEPS + PUSH_STEPS]  # a robot that fell was reset
    assert sink == pytest.approx(load / STIFFNESSES[1], rel=0.2)
    assert max(creep) < 0.03, creep
    friction = [push - v / (9.81 * duration) for push, v in zip(SLIDES, gained, strict=True)]
    assert friction == pytest.approx([dynamic for _, dynamic in FRICTIONS], abs=0.075)
