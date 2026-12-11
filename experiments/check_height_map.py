# ruff: noqa: T201  # a script reporting to the terminal
"""Check the `perception` height map against references.

    python experiments/check_height_map.py mixed [G1|AnymalD]  # Mixed (PhysX): vs the ray caster RMA's critic uses
    python experiments/check_height_map.py snow [G1|AnymalD]   # snow strip (Newton): vs the soil, before/after carving

Noise is off; both read body z - ground z - 0.5, unclipped.
"""

import sys
from typing import cast

import gymnasium as gym
import torch
import warp as wp
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.grounds.base import started_grounds
from oamt.grounds.soil import SoilField
from oamt.strip.env import Strip
from oamt.tasks.perception import height_map


def term(env: ManagerBasedRLEnv) -> height_map:
    manager = env.observation_manager
    names = manager.active_terms["perception"]
    cfg = manager._group_obs_term_cfgs["perception"][names.index("height_map")]  # noqa: SLF001
    return cast(height_map, cfg.func)


def raw(env: ManagerBasedRLEnv) -> torch.Tensor:
    t = term(env)
    return t(env, cast(SceneEntityCfg, t.cfg.params["asset_cfg"]))


def stats(label: str, err: torch.Tensor) -> None:
    a = err.abs().flatten()
    print(
        f"{label}: mean |err| {a.mean():.4f} m  p95 {a.quantile(0.95):.4f}  max {a.max():.4f}"
        f"  share > 5 cm {(a > 0.05).float().mean():.4f}  (n={a.numel()})"
    )


def mixed(robot: str) -> None:
    from isaaclab.envs import mdp  # noqa: PLC0415

    from oamt.tasks.rma import add_ground_scans  # noqa: PLC0415

    task = f"Oamt-Bench-Mixed-Perceptive-{robot}"
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 512
    env_cfg.observations.perception.enable_corruption = False
    add_ground_scans(env_cfg, env_cfg.perception_body)
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg).unwrapped)
        env.reset()
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        errs = []
        with torch.inference_mode():
            for _ in range(50):
                env.step(actions)
                ours = raw(env)
                scan = mdp.height_scan(env, SceneEntityCfg("height_scanner"))
                ok = torch.isfinite(scan)
                errs.append((ours - scan)[ok])
        stats("height map - multi-mesh ray caster", torch.cat(errs))
        env.close()


def snow(robot: str) -> None:
    task = f"Oamt-Strip-Snow-{robot}"
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 2
    env_cfg.observations.perception.enable_corruption = False
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg).unwrapped)
        env.reset()
        soil = next(g for g in started_grounds(env) if isinstance(g, SoilField))
        robot = env.scene["robot"]
        pit = cast(Strip, env.cfg).strip.layout().pit
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        pose = robot.data.root_pose_w.torch.clone()
        pose[:, 0] = env.scene.env_origins[:, 0] + pit.x + pit.length / 2
        robot.write_root_pose_to_sim_index(root_pose=pose)
        t = term(env)
        with torch.inference_mode():
            for _ in range(5):
                env.step(actions)
            before = raw(env)
            # the ground under each grid point: true soil surface where the point is over the patch
            body = robot.data.body_pos_w.torch[:, t.body]
            ground = body[:, None, 2] - before - 0.5
            print(f"ground z under the grid (world): {ground.min():.3f} .. {ground.max():.3f}")
            print(f"pit floor z {pit.z - pit.depth:.3f}, snow rest surface z {pit.z:.3f}")
            surface = soil.surface()
            print(
                f"soil surface after 5 steps: {surface.min():.3f} .. {surface.max():.3f} (prints lower it)"
            )
            # lower env 0's whole field by 5 cm
            _, _, _, _, nrow, ncol = soil.grid
            start = int(soil.offsets[0])
            wp.to_torch(soil.elevations)[start : start + nrow * ncol] -= 0.05 / pit.depth
            after = raw(env)
        delta = after - before  # heights read 5 cm deeper where the grid is over the soil
        n = t.points.shape[0]
        print(
            f"env 0: points whose height grew by 5 cm: {int(((delta[0] - 0.05).abs() < 1e-3).sum())} of {n}"
        )
        print(f"env 1 (untouched): max change {delta[1].abs().max():.5f}")
        env.close()


if __name__ == "__main__":
    mode, robot = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "G1"
    del sys.argv[1:]  # resolve_task_config reads the rest as Hydra overrides
    {"mixed": mixed, "snow": snow}[mode](robot)
