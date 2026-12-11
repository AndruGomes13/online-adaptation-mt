# ruff: noqa: T201  # a script reporting to the terminal
"""Time the `perception` height map on G1 Mixed: building the map at startup, and one lookup of every env.

python experiments/bench_height_map.py [num_envs]
"""

import sys
import time
from typing import cast

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.tasks.perception import ground_height_map

TASK = "Oamt-Bench-Mixed-Perceptive-G1"


def main() -> None:
    num_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    del sys.argv[1:]  # resolve_task_config reads the rest as Hydra overrides
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = num_envs
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hmap = ground_height_map(env)
        torch.cuda.synchronize()
        build = time.perf_counter() - t0
        print(
            f"map build: {build:.3f} s, grid {tuple(hmap.heights.shape)}, {hmap.heights.numel() * 4 / 2**20:.1f} MiB"
        )

        manager = env.observation_manager
        with torch.inference_mode():
            for group in ("policy", "perception"):
                for _ in range(10):
                    manager.compute_group(group)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                reps = 200
                for _ in range(reps):
                    manager.compute_group(group)
                torch.cuda.synchronize()
                print(
                    f"compute_group({group}) at {num_envs} envs: {(time.perf_counter() - t0) / reps * 1e3:.3f} ms"
                )
            actions = torch.zeros(num_envs, env.action_manager.total_action_dim, device=env.device)
            for _ in range(5):
                env.step(actions)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                env.step(actions)
            torch.cuda.synchronize()
            print(f"env.step at {num_envs} envs: {(time.perf_counter() - t0) / 50 * 1e3:.2f} ms")
        env.close()


if __name__ == "__main__":
    main()
