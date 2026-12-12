# ruff: noqa: T201  # a script reporting to the terminal
"""Why does a policy drift sideways on the strip? Lateral velocity, heading and lateral position over a straight walk.

    python experiments/drift_probe.py <task> <checkpoint> <physics> [override ...]

Runs the flat strip (no pit) at 1 m/s for 10 s and prints per second the mean over envs of the base's lateral
velocity (body frame), its yaw, and its lateral offset from the start; then the envs still walking at 10 s. Extra
`key=value` overrides set the command, e.g. `env.commands.base_velocity.lookahead=1.0`.
"""

import sys
from typing import cast

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import oamt.tasks  # noqa: F401
from oamt.cli.eval import load_policy, task_cfgs


def main() -> None:
    task, checkpoint, physics = sys.argv[1:4]
    extra = tuple(sys.argv[4:])
    speed = 1.0
    del sys.argv[1:]
    env_cfg, agent_cfg = task_cfgs(
        task,
        physics,
        "cuda:0",
        (
            "env.strip.ground=flat",
            f"env.commands.base_velocity.speeds=[{speed}]",
            "env.strip.pit_length=12.0",
            *extra,
        ),
    )
    env_cfg.scene.num_envs = 8
    env_cfg.seed = 42
    with launch_simulation(env_cfg, {"device": "cuda:0"}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        pi = load_policy(env, checkpoint, "cuda:0")
        robot = base.scene["robot"]
        obs = env.get_observations()
        y0 = (robot.data.root_pos_w.torch[:, 1] - base.scene.env_origins[:, 1]).clone()
        per_s = int(1.0 / base.step_dt)
        print(
            f"{task} on {physics} at {speed} m/s {' '.join(extra)}: per second, mean (std) over"
            f" {base.num_envs} envs"
        )
        print(
            f"{'t [s]':>6}{'vx body':>10}{'vy body':>14}{'yaw [deg]':>14}{'yaw rate':>12}{'y [m]':>14}"
        )
        alive = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
        acc = []
        with torch.inference_mode():
            for step in range(10 * per_s):
                obs, _, dones, _ = env.step(pi(obs))
                pi.reset(dones)
                alive &= ~dones.bool()
                v = robot.data.root_lin_vel_b.torch
                _, _, yaw = euler_xyz_from_quat(robot.data.root_quat_w.torch)
                y = robot.data.root_pos_w.torch[:, 1] - base.scene.env_origins[:, 1] - y0
                acc.append(
                    torch.stack(
                        [
                            v[:, 0],
                            v[:, 1],
                            torch.rad2deg(yaw),
                            robot.data.root_ang_vel_b.torch[:, 2],
                            y,
                        ],
                        -1,
                    )
                )
                if (step + 1) % per_s == 0:
                    a = torch.stack(acc)[:, alive]  # (steps, envs, 5)
                    m, s = a.mean(dim=(0, 1)), a.mean(dim=0).std(dim=0)
                    print(
                        f"{(step + 1) // per_s:>6}{m[0]:>10.3f}{m[1]:>8.3f} ({s[1]:.3f}){m[2]:>8.2f} ({s[2]:.2f})"
                        f"{m[3]:>12.3f}{m[4]:>8.3f} ({s[4]:.3f})   alive {int(alive.sum())}"
                    )
                    acc = []
        print(
            f"SUMMARY {' '.join(extra) or 'baseline'}: walking at 10 s {int(alive.sum())}/{base.num_envs}"
        )
        env.close()


if __name__ == "__main__":
    main()
