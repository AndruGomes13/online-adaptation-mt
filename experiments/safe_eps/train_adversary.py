"""Train a learned push adversary (`oamt.safe_eps.adversary`) against a frozen robot policy, by evolution strategies.

    uv run experiments/safe_eps/train_adversary.py <robot ckpt> out_dir --physics ovphysx

The robot walks the training task (`Oamt-Eps-Rough-AnymalD`: rough terrain, random commands, eps ~ U(0, 1) redrawn,
the push level = eps). Each generation, `pairs` antithetic pairs theta +- sigma noise each steer the pushes of
`envs_per_member` robots for `rollout_s`. A member's fitness is its robots' falls per minute plus the mean velocity
tracking error (m/s); the update is Adam on the centred-rank gradient estimate. The adversary never leaves the
budget: it only picks direction and a share of level x max force.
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
from oamt.safe_eps import adversary as adv  # noqa: E402
from oamt.safe_eps.disturbance import EpsilonCommand  # noqa: E402

app = cyclopts.App(help=__doc__)


@app.default
@torch.inference_mode()
def main(
    policy: Path,
    output: Path,
    *,
    task: str = "Oamt-Eps-Rough-AnymalD",
    generations: int = 40,
    pairs: int = 32,
    envs_per_member: int = 64,
    rollout_s: float = 10.0,
    sigma: float = 0.1,
    lr: float = 0.05,
    seed: int = 0,
    init: Path | None = None,
    physics: str | None = None,
    device: str = "cuda:0",
) -> None:
    """Run ES and write `output`/theta.pt (the mean weights) and log.csv.

    Args:
        policy: The robot checkpoint the adversary is trained against (frozen).
        output: Directory.
        task: The training task the robot walks.
        generations: ES generations.
        pairs: Antithetic pairs per generation (population 2 x pairs).
        envs_per_member: Robots per population member.
        rollout_s: Rollout per generation [s].
        sigma: Parameter noise.
        lr: Adam step.
        seed: Seed.
        init: Weights to start from (a previous `theta.pt`), to continue a run.
        physics: Backend preset.
        device: Simulation device.
    """
    members = 2 * pairs
    env_cfg, agent_cfg = task_cfgs(task, physics, device, ())
    env_cfg.scene.num_envs = members * envs_per_member
    env_cfg.seed = seed
    env_cfg.curriculum.terrain_levels = (
        None  # fixed terrain spread, so fitness compares like with like
    )
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        n, dev, dt = base.num_envs, base.device, base.step_dt
        member = torch.arange(n, device=dev) // envs_per_member
        term = cast(EpsilonCommand, base.command_manager.get_term("eps"))
        actor = load_policy(env, str(policy), device)
        robot = base.scene["robot"]
        torch.manual_seed(seed)
        theta = (torch.load(init) if init is not None else adv.init_theta(seed=seed)).to(dev)
        m = torch.zeros_like(theta)
        v = torch.zeros_like(theta)
        log = []
        steps = int(rollout_s / dt)
        for gen in range(generations):
            noise = torch.randn(pairs, adv.NUM_PARAMS, device=dev)
            pop = torch.cat([theta + sigma * noise, theta - sigma * noise])  # (members, P)
            term.adversary = pop[member].contiguous()
            obs, _ = env.reset()
            obs = env.get_observations()
            falls = torch.zeros(n, device=dev)
            err = torch.zeros(n, device=dev)
            for _ in range(steps):
                obs, _, dones, extras = env.step(actor(obs))
                falls += (dones.bool() & ~extras["time_outs"].bool()).float()
                command = base.command_manager.get_command("base_velocity")
                err += (command[:, :2] - robot.data.root_lin_vel_b.torch[:, :2]).norm(dim=1)

            def per_member(x: torch.Tensor) -> torch.Tensor:
                return torch.zeros(members, device=dev).index_add_(0, member, x) / envs_per_member

            fitness = per_member(falls) * 60.0 / rollout_s + per_member(err) / steps
            # centred ranks, then the antithetic gradient
            ranks = torch.empty_like(fitness)
            ranks[fitness.argsort()] = torch.arange(members, device=dev, dtype=fitness.dtype)
            ranks = ranks / (members - 1) - 0.5
            grad = ((ranks[:pairs] - ranks[pairs:]).unsqueeze(1) * noise).sum(0) / (pairs * sigma)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            theta = theta + lr * (m / (1 - 0.9 ** (gen + 1))) / (
                (v / (1 - 0.999 ** (gen + 1))).sqrt() + 1e-8
            )
            row = {
                "generation": gen,
                "falls_per_min_mean": (falls.sum().item() / n) * 60.0 / rollout_s,
                "falls_per_min_best": per_member(falls).max().item() * 60.0 / rollout_s,
                "track_err_mean": err.sum().item() / (n * steps),
                "fitness_mean": fitness.mean().item(),
            }
            log.append(row)
            print(row)  # noqa: T201
            output.mkdir(parents=True, exist_ok=True)
            torch.save(theta.cpu(), output / "theta.pt")
        env.close()
    with (output / "log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)


if __name__ == "__main__":
    app()
