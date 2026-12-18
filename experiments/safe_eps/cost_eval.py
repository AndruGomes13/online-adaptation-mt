"""What a high eps costs without any disturbance: falls, tracking, power and cost of transport per policy and command.

    uv run experiments/safe_eps/cost_eval.py Oamt-Eps-Eval-Flat-AnymalD out.csv fix0=<ckpt>@0.0 ... --physics ovphysx \
        --command 0.5,0,0 --command 1.0,0,0 --command 1.5,0,0 --command 2.0,0,0 --command 0.5,0,1.0

Every (policy, command) gets `--replicas` robots for one episode of `--episode-s`, no pushes (level 0). The command is
held fixed (no heading control). On the rough task, `--rows` picks the terrain difficulty rows the robots stand on.
Power is sum |tau * qdot| over the joints; COT is energy / (m g distance walked), the distance the base's planar path.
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
from oamt.terrain.rough import column_sub_terrains  # noqa: E402

app = cyclopts.App(help=__doc__)
CMD = slice(9, 12)  # the velocity command in the policy observation


@app.default
@torch.inference_mode()
def main(
    task: str,
    output: Path,
    policies: list[str],
    *,
    command: tuple[str, ...] = ("1.0,0,0",),
    replicas: int = 16,
    episode_s: float = 20.0,
    rows: tuple[int, ...] = (),
    seed: int = 0,
    physics: str | None = None,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Run and write `output` (one row per robot).

    Args:
        task: An `Oamt-Eps-Eval-*` task.
        output: CSV path.
        policies: `label=path@eps`.
        command: `vx,vy,yaw_rate`; repeat.
        replicas: Robots per (policy, command).
        episode_s: Episode length [s].
        rows: Rough terrain: the difficulty rows to stand on (cycled over replicas).
        seed: Seed.
        physics: Backend preset.
        device: Simulation device.
        overrides: Extra config overrides.
    """
    cmds = [tuple(float(x) for x in c.split(",")) for c in command]
    blocks = []
    for entry in policies:
        label, spec = entry.split("=", 1)
        path, _, e = spec.rpartition("@")
        blocks += [(label, path, float(e), c) for c in cmds]
    env_cfg, agent_cfg = task_cfgs(task, physics, device, overrides)
    env_cfg.scene.num_envs = len(blocks) * replicas
    env_cfg.episode_length_s = episode_s
    env_cfg.seed = seed
    c = env_cfg.commands.base_velocity
    c.rel_heading_envs = 0.0
    c.heading_command = False
    c.ranges.heading = None
    c.rel_standing_envs = 0.0
    c.resampling_time_range = (1.0e9, 1.0e9)
    c.debug_vis = False
    env_cfg.events.reset_base.params["velocity_range"] = {}
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        n, dev, dt = base.num_envs, base.device, base.step_dt
        block = torch.arange(n, device=dev) // replicas
        replica = torch.arange(n, device=dev) % replicas
        term = cast(EpsilonCommand, base.command_manager.get_term("eps"))
        term.eps_fixed = torch.tensor([b[2] for b in blocks], device=dev)[block]
        term.level_fixed = torch.zeros(n, device=dev)
        target = torch.tensor([b[3] for b in blocks], device=dev)[block]
        terrain = base.scene.terrain
        names = ["flat"] * n
        if rows and terrain is not None and terrain.terrain_origins is not None:
            num_rows, num_cols = terrain.terrain_origins.shape[:2]
            col = replica % num_cols
            row = torch.tensor(rows, device=dev)[replica % len(rows)].clamp(max=num_rows - 1)
            terrain.env_origins[:] = terrain.terrain_origins[row, col]
            gen = terrain.cfg.terrain_generator
            columns = column_sub_terrains(gen)
            names = [columns[j] for j in col.tolist()]
        paths = sorted({b[1] for b in blocks})
        loaded = {p: load_policy(env, p, device) for p in paths}
        masks = [(p, torch.tensor([b[1] == p for b in blocks], device=dev)[block]) for p in paths]
        torch.manual_seed(seed)
        env.reset()
        cmd_term = base.command_manager.get_term("base_velocity")
        cmd_term.vel_command_b[:] = target
        obs = env.get_observations()
        robot = base.scene["robot"]
        mass = robot.data.body_mass.torch.sum(1)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
        energy = torch.zeros(n, device=dev)
        dist = torch.zeros(n, device=dev)
        lin = torch.zeros(n, device=dev)
        yaw = torch.zeros(n, device=dev)
        steps = torch.zeros(n, device=dev)
        total = int(round(episode_s / dt)) - 1
        for _ in range(total):
            obs["policy"][:, CMD] = target
            obs["policy"][:, -1] = term.eps
            actions = torch.zeros(n, base.action_manager.total_action_dim, device=dev)
            for p, m in masks:
                actions[m] = loaded[p](obs[m])
            obs, _, dones, extras = env.step(actions)
            cmd_term.vel_command_b[:] = target
            data = robot.data
            g = (alive & ~dones.bool()).float()
            power = (data.applied_torque.torch * data.joint_vel.torch).abs().sum(1)
            energy += g * power * dt
            dist += g * data.root_lin_vel_w.torch[:, :2].norm(dim=1) * dt
            lin += g * (target[:, :2] - data.root_lin_vel_b.torch[:, :2]).norm(dim=1)
            yaw += g * (target[:, 2] - data.root_ang_vel_b.torch[:, 2]).abs()
            steps += g
            new_fall = alive & dones.bool() & ~extras["time_outs"].bool()
            fell |= new_fall
            alive &= ~dones.bool()
            if not alive.any():
                break
        env.close()
    rows_out = []
    for i in range(n):
        label, _, e, cmd = blocks[int(block[i])]
        s = max(steps[i].item(), 1.0)
        speed = (cmd[0] ** 2 + cmd[1] ** 2) ** 0.5
        # a fallen robot's remaining time counts as the full command error
        lin_full = (lin[i].item() + speed * (total - s)) / total
        rows_out.append(
            {
                "policy": label, "eps": e, "vx": cmd[0], "vy": cmd[1], "yaw_rate": cmd[2], "terrain": names[i],
                "fell": int(fell[i]), "time_s": s * dt, "lin_err": lin[i].item() / s, "lin_err_full": lin_full,
                "yaw_err": yaw[i].item() / s, "power_w": energy[i].item() / (s * dt),
                "cot": energy[i].item() / (mass[i].item() * 9.81 * max(dist[i].item(), 1e-3)),
                "distance_m": dist[i].item(),
            }
        )  # fmt: skip
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        f.write(f"# task={task} physics={physics} seed={seed} replicas={replicas}\n")
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f"wrote {len(rows_out)} robots to {output}")  # noqa: T201


if __name__ == "__main__":
    app()
