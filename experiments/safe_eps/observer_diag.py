"""Why the momentum observer drifted after ~60 s (fixed: the sensor timestamps, see `tasks.for_evaluation`).

Robots walk 100 s undisturbed; per second, the observer's residual per axis, the momentum and its finite-difference rate, the measured contact force, the weight, and the base position.

    uv run experiments/safe_eps/observer_diag.py <cond ckpt> out.csv [--speed 0.7]
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import cast

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli.eval import load_policy, task_cfgs  # noqa: E402
from oamt.safe_eps.disturbance import EpsilonCommand  # noqa: E402
from oamt.safe_eps.signals import RobotSignals  # noqa: E402

app = cyclopts.App()


@app.default
@torch.inference_mode()
def main(
    policy: Path, output: Path, *, speed: float = 0.7, num_envs: int = 16, seconds: float = 100.0
) -> None:
    task = "Oamt-Eps-Eval-Flat-AnymalD"
    env_cfg, agent_cfg = task_cfgs(task, "ovphysx", "cuda:0", ())
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = seconds + 5
    c = env_cfg.commands.base_velocity
    c.ranges.lin_vel_x = (speed, speed)
    c.ranges.lin_vel_y = (0.0, 0.0)
    c.ranges.heading = (0.0, 0.0)
    c.rel_standing_envs = 0.0
    c.resampling_time_range = (1.0e9, 1.0e9)
    with launch_simulation(env_cfg, {"device": "cuda:0"}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        term = cast(EpsilonCommand, base.command_manager.get_term("eps"))
        term.eps_fixed = torch.full((num_envs,), 0.5, device=base.device)
        term.level_fixed = torch.zeros(num_envs, device=base.device)
        actor = load_policy(env, str(policy), "cuda:0")
        env.reset()
        obs = env.get_observations()
        sig = RobotSignals(base)
        robot = base.scene["robot"]
        weight = sig.masses.sum(1) * 9.81
        rows = []
        p_prev = sig.momentum()
        steps = int(seconds / base.step_dt)
        acc = {k: torch.zeros(num_envs, 3, device=base.device) for k in ("r", "dp", "fc")}
        for k in range(steps):
            obs, _, dones, _ = env.step(actor(obs))
            sig.update(dones.nonzero().flatten())
            p = sig.momentum()
            acc["r"] += sig.force_hat
            acc["dp"] += (p - p_prev) / base.step_dt
            acc["fc"] += sig.contact_force()
            p_prev = p
            if (k + 1) % 50 == 0:
                pos = robot.data.root_pos_w.torch
                for i in range(num_envs):
                    rows.append(
                        {
                            "t": round((k + 1) * base.step_dt, 2), "env": i,
                            **{f"{n}_{a}": acc[n][i, j].item() / 50 for n in acc for j, a in enumerate("xyz")},
                            "weight": weight[i].item(), "px": pos[i, 0].item(), "py": pos[i, 1].item(),
                            "pz": pos[i, 2].item(), "done": int(dones[i]),
                            "integral_z": sig.observer.integral[i, 2].item(), "p_z": p[i, 2].item(),
                        }
                    )  # fmt: skip
                for v in acc.values():
                    v.zero_()
        env.close()
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    app()
