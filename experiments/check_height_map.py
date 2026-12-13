# ruff: noqa: T201  # a script reporting to the terminal
"""Check the `perception` height map against references.

    python experiments/check_height_map.py [G1|AnymalD]  # Mixed (PhysX): vs the ray caster RMA's critic uses

Noise is off; both read body z - ground z - 0.5, unclipped.
"""

import sys
from typing import cast

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.tasks.perception import height_map, perception_term


def term(env: ManagerBasedRLEnv) -> height_map:
    found = perception_term(env)
    assert found is not None, "the task has no perception group"
    return found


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


if __name__ == "__main__":
    robot = sys.argv[1] if len(sys.argv) > 1 else "G1"
    del sys.argv[1:]  # resolve_task_config reads the rest as Hydra overrides
    mixed(robot)
