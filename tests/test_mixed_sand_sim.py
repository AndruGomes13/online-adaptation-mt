"""Sim test of the Mixed-Sand tasks: robots dropped on zero actions in the deepest sand pits and on flat rigid tiles.

Neither robot stands for long on zero actions (the G1 falls on rigid ground too, the ANYmal's feet splay in sand),
so the test watches the half second after they land, and checks what no policy changes: in the pits the sand alone
carries the robots, the feet sink a few centimetres and hold still (the elastoplastic sand does not chatter), the
contact rewards count them in contact though the sensor reads nothing, the env factors see the sand under each foot
and the height scans see its surface, not the pit floor. On the rigid tiles the sand does nothing.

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
from oamt.sand.contacts import SAND_DEPTH_SCALE, SandContacts
from oamt.sand.rft_action import sand_term
from oamt.tasks.anymal_d.bench import FOOT as ANYMAL_FOOT
from oamt.tasks.g1.rwm import FOOT as G1_FOOT
from oamt.terrain.mixed import MixedTerrainImporter

SETTLE_S, MEASURE_S = 0.3, 0.3  # from the drop: landing, then the window measured


@pytest.mark.parametrize(
    ("task", "num_feet", "sole"),
    [
        # sole: how far the foot's collider reaches below its link (the sphere's radius, the ankle's height)
        ("Oamt-Bench-Mixed-Sand-Rma-Adapt-AnymalD", 4, ANYMAL_FOOT.radius),
        ("Oamt-Bench-Mixed-Sand-Rma-Adapt-G1", 2, -G1_FOOT.offset[2]),
    ],
)
def test_sand_pits_carry_the_robots(task: str, num_feet: int, sole: float) -> None:
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=["physics=ovphysx"])
    env_cfg.scene.num_envs = 64
    # the terrain curriculum would move the robots off the tiles assigned below on reset
    env_cfg.curriculum.terrain_levels = None
    env_cfg.events.push_robot = None
    env_cfg.events.reset_base.params["velocity_range"] = {}
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg).unwrapped)
        terrain = cast(MixedTerrainImporter, env.scene.terrain)
        assert terrain.terrain_origins is not None and terrain.sand_tiles is not None
        depth = terrain.sand_tiles.depth
        sand_cols = torch.nonzero(depth.amax(dim=0) > 0).flatten()
        assert len(sand_cols) == 5
        # even envs: the deepest sand pits; odd envs: the rigid compliant tiles (flat)
        n = env.num_envs
        deepest = depth.shape[0] - 1
        sand_col = sand_cols[torch.arange(n // 2, device=env.device) % len(sand_cols)]
        rigid = [(r, c) for r, c, k in terrain.compliant_tiles if k == 0.0]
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
                sink.append((surface - feet_z + sole).mean(dim=1))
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

        # the contact rewards count the feet carried by the sand as in contact, with timers kept across steps
        # (one `SandContacts` per reward term's selection of the sensor's bodies, made once)
        assert 1 <= len(term.contacts) <= 2, list(term.contacts)
        for contacts in term.contacts.values():
            assert isinstance(contacts, SandContacts) and len(contacts.sensor_ids) == num_feet
            sensed = contacts.sensor.data.net_forces_w.torch[:, contacts.sensor_ids].norm(dim=-1)
            stance = contacts.in_contact()
            assert (stance[in_sand].sum(dim=1) >= num_feet - 1).all()
            assert (sensed[in_sand] < 1.0).all(), "a foot in the sand touches the pit"
            assert (contacts.contact_time[in_sand].amax(dim=1) > MEASURE_S).all(), (
                contacts.contact_time
            )

        obs = env.observation_manager.compute()
        factors = cast(torch.Tensor, obs["env_factors"])
        sand_feet = factors[:, -(num_feet + 2) : -2] * SAND_DEPTH_SCALE
        torch.testing.assert_close(
            sand_feet[in_sand], torch.full_like(sand_feet[in_sand], float(depth[deepest].max()))
        )
        assert float(sand_feet[~in_sand].abs().max()) == 0.0
        # the scans hit the sand's surface (z = 0), not the floor of the pit below it
        hits = env.scene["height_scanner"].data.ray_hits_w
        hits = getattr(hits, "torch", hits)[..., 2]
        assert float(hits[in_sand].abs().max()) < 0.01
        env.close()
