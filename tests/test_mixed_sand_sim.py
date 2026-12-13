"""Sim test of Mixed-Sand: ANYmal-Ds dropped on zero actions in the deepest sand pits and on flat rigid tiles.

Over the half second after landing, the sand alone carries the robots, the feet sink without chattering (up to ~11 cm in the softest sand), and
the air-time reward counts them in contact; on the rigid tiles the sand does nothing.

Opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_mixed_sand_sim.py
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
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.sand.contacts import feet_air_time
from oamt.sand.rft_action import sand_term
from oamt.tasks.anymal_d.bench import FOOT
from oamt.terrain.mixed import MixedTerrainImporter

TASK = "Oamt-Bench-Mixed-Sand-AnymalD"
NUM_FEET = 4
SOLE = FOOT.radius  # how far the foot sphere reaches below its link
SETTLE_S, MEASURE_S = 0.3, 0.3  # from the drop: landing, then the window measured


def test_sand_pits_carry_the_robots() -> None:
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    env_cfg.scene.num_envs = 64
    # the terrain curriculum would move the robots off the tiles assigned below on reset
    env_cfg.curriculum.terrain_levels = None
    env_cfg.events.push_robot = None
    env_cfg.events.reset_base.params["velocity_range"] = {}
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        terrain = cast(MixedTerrainImporter, env.scene.terrain)
        assert terrain.terrain_origins is not None and terrain.sand_tiles is not None
        depth = terrain.sand_tiles.depth
        sand_cols = torch.nonzero(depth.amax(dim=0) > 0).flatten()
        assert len(sand_cols) == 5
        # even envs: the deepest sand pits; odd envs: the rigid compliant tiles (flat)
        n = env.num_envs
        deepest = depth.shape[0] - 1
        sand_col = sand_cols[torch.arange(n // 2, device=env.device) % len(sand_cols)]
        rigid = [
            (r, c)
            for r, c, k in terrain.compliant_tiles
            if k == 0.0 and torch.isinf(terrain.tile_friction[r, c])  # rigid and not slippery
        ]
        rigid_tiles = torch.tensor(rigid, device=env.device)[torch.arange(n // 2) % len(rigid)]
        rows = torch.empty(n, dtype=torch.long, device=env.device)
        cols = torch.empty_like(rows)
        rows[0::2], cols[0::2] = deepest, sand_col
        rows[1::2], cols[1::2] = rigid_tiles[:, 0], rigid_tiles[:, 1]
        terrain.env_origins[:] = terrain.terrain_origins[rows, cols]
        in_sand = torch.arange(n, device=env.device) % 2 == 0
        env.reset()

        term = sand_term(env)
        robot = env.scene["robot"]
        weight = float(robot.data.body_mass.torch[0].sum()) * 9.81
        feet = robot.find_bodies(term.cfg.bodies[0].body_names, preserve_order=True)[0]
        actions = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
        lift, sink, foot_vz = [], [], []
        ended = torch.zeros(n, dtype=torch.bool, device=env.device)
        settle, measure = round(SETTLE_S / env.step_dt), round(MEASURE_S / env.step_dt)
        for step in range(settle + measure):
            _, _, terminated, _, _ = env.step(actions)
            ended |= terminated
            assert torch.isfinite(term.body_force).all()
            if step >= settle:
                lift.append(term.body_force[..., 2].sum(dim=1))
                feet_z = robot.data.body_link_pos_w.torch[:, feet, 2]
                surface, _ = term.sand_under(robot.data.body_link_pos_w.torch[:, feet])
                sink.append((surface - feet_z + SOLE).mean(dim=1))
                foot_vz.append(robot.data.body_com_lin_vel_w.torch[:, feet, 2])

        # the sand carries the robots in the pits, and nothing on the rigid tiles
        carried = torch.stack(lift).mean(dim=0) / weight
        # on average; one robot can still be slowing down after landing on soft sand
        assert 0.85 < float(carried[in_sand].mean()) < 1.15, carried[in_sand]
        assert (carried[in_sand] > 0.5).all() and (carried[in_sand] < 1.5).all(), carried[in_sand]
        assert float(term.body_force[~in_sand].abs().max()) == 0.0
        sunk = torch.stack(sink).mean(dim=0)[in_sand]
        assert (sunk > 0.0).all() and (sunk < 0.15).all(), sunk
        # the feet in the sand move about as much as on rigid ground: pure 3D-RFT made them chatter at ~1.5 m/s RMS
        vz_rms = torch.stack(foot_vz).square().mean(dim=(0, 2)).sqrt()
        assert float(vz_rms[in_sand].mean()) < max(0.5, 2.0 * float(vz_rms[~in_sand].mean())), (
            vz_rms
        )
        assert not ended[in_sand].any(), "a robot in the sand was terminated"

        # the air-time reward counts the feet carried by the sand as in contact, with its timers kept across steps
        contacts = env.reward_manager.get_term_cfg("feet_air_time").func
        assert isinstance(contacts, feet_air_time) and len(contacts.sensor_ids) == NUM_FEET
        sensed = contacts.sensor.data.current_contact_time.torch[:, contacts.sensor_ids]
        assert (sensed[in_sand] == 0.0).all(), "a foot in the sand touches the pit"
        assert (contacts.in_contact()[in_sand].sum(dim=1) >= NUM_FEET - 1).all()
        assert (contacts.contact_time[in_sand].amax(dim=1) > MEASURE_S).all(), contacts.contact_time

        env.close()
