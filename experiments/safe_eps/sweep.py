"""Workstream 1's sweep: falls, tracking and margins over (eps the policy reads) x (true push level) x ground.

    uv run experiments/safe_eps/sweep.py Oamt-Eps-Eval-Rough-AnymalD out.csv cond=<run>/model_1499.pt \
        fix0=<run0>/model_1499.pt@0.0 fix1=<run1>/model_1499.pt@1.0 --physics ovphysx

A policy given without `@eps` is eps-conditioned: it is run at every eps of `--eps`; one with `@eps` reads that eps
throughout (a fixed-eps policy). Every policy meets every level of `--levels`. Each (policy, eps, level) gets
`--replicas` envs; on the rough terrain replica r stands on column r mod 20 at a spread of rows, so every pair meets
every terrain type. One CSV row per episode.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import cast

import cyclopts
import numpy as np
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
from oamt.terrain.rough import column_sub_terrains  # noqa: E402

app = cyclopts.App(help=__doc__)
FIELDS = [
    "policy", "eps", "level", "ground", "terrain", "row", "env", "replica", "episode", "fell", "ended_by",
    "length_s", "return", "lin_err", "yaw_err", "cmd_speed", "min_margin", "max_tilt_deg", "min_height",
    "near_miss_s", "mean_push_n", "mean_force_err_n", "mean_force_hat_n",
]  # fmt: skip


def _commit() -> str:
    path = Path(__file__).resolve().parents[2] / "COMMIT"
    return path.read_text().strip() if path.exists() else "unknown"


@app.default
@torch.inference_mode()
def main(
    task: str,
    output: Path,
    policies: list[str],
    *,
    eps: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    levels: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
    replicas: int = 20,
    episodes: int = 2,
    episode_s: float = 20.0,
    near_miss: float = 0.5,
    record: Path | None = None,
    seed: int = 0,
    physics: str | None = None,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Run the sweep and write `output` (CSV, one row per episode).

    Args:
        task: An `Oamt-Eps-Eval-*` or `Oamt-Eps-Arena-*` task.
        output: CSV path.
        policies: `label=path` (eps-conditioned) or `label=path@eps` (fixed eps).
        eps: The eps grid for conditioned policies.
        levels: True push levels (share of max force); above 1 is outside every budget.
        replicas: Envs per (policy, eps, level).
        episodes: Episodes counted per env.
        episode_s: Episode length [s].
        near_miss: Margin below which a step counts as a near miss.
        record: `.npz` of every 5th step's policy observation, observed force, eps, level, env, episode and time, for
            the safety head (`safety_head.py`); joined to the CSV's episodes by (env, episode).
        seed: Env and torch seed.
        physics: Backend preset, e.g. `ovphysx` or `newton_mjwarp`.
        device: Simulation device.
        overrides: Extra `key=value` config overrides.
    """
    # (label, path, eps read, level) per block of `replicas` envs
    blocks: list[tuple[str, str, float, float]] = []
    for entry in policies:
        label, spec = entry.split("=", 1)
        path, _, fixed = spec.partition("@")
        for e in [float(fixed)] if fixed else eps:
            blocks += [(label, path, e, level) for level in levels]
    env_cfg, agent_cfg = task_cfgs(task, physics, device, overrides)
    env_cfg.scene.num_envs = len(blocks) * replicas
    env_cfg.episode_length_s = episode_s
    env_cfg.seed = seed
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        n = base.num_envs
        block_of = torch.arange(n, device=base.device) // replicas
        replica = torch.arange(n, device=base.device) % replicas
        term = cast(EpsilonCommand, base.command_manager.get_term("eps"))
        term.eps_fixed = torch.tensor([b[2] for b in blocks], device=base.device)[block_of]
        term.level_fixed = torch.tensor([b[3] for b in blocks], device=base.device)[block_of]
        terrain = base.scene.terrain
        gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
        names = ["-"] * n
        rows = [0] * n
        if gen is not None and terrain is not None and terrain.terrain_origins is not None:
            num_rows, num_cols = terrain.terrain_origins.shape[:2]
            col = replica % num_cols
            row = (replica * 7) % num_rows  # the same tiles for every (policy, eps, level) cell
            terrain.env_origins[:] = terrain.terrain_origins[row, col]
            columns = column_sub_terrains(gen)
            names = [columns[c] for c in col.tolist()]
            rows = row.tolist()
        paths = sorted({b[1] for b in blocks})
        loaded = {p: load_policy(env, p, device) for p in paths}
        groups = [
            (p, (torch.tensor([b[1] == p for b in blocks], device=base.device)[block_of]))
            for p in paths
        ]
        torch.manual_seed(seed)
        obs, _ = env.reset()
        obs = env.get_observations()
        signals = RobotSignals(base)
        command_term = base.command_manager.get_term("base_velocity")
        robot = base.scene["robot"]
        dt = base.step_dt
        acc = {
            k: torch.zeros(n, device=base.device)
            for k in ("ret", "len", "lin", "yaw", "nm", "push", "ferr", "fhat", "cmd")
        }
        min_margin = torch.full((n,), math.inf, device=base.device)
        max_tilt = torch.zeros(n, device=base.device)
        min_height = torch.full((n,), math.inf, device=base.device)
        finished = torch.zeros(n, dtype=torch.long, device=base.device)
        terms = base.termination_manager.active_terms
        out_rows: list[dict[str, object]] = []
        samples: dict[str, list[torch.Tensor]] = defaultdict(list)
        step = 0
        while (live := finished < episodes).any():
            if record is not None and step % 5 == 0:
                keep = live.nonzero().flatten()
                samples["obs"].append(obs["policy"][keep].half().cpu())
                samples["force"].append(
                    (signals.force_hat[keep].norm(dim=1) / term.cfg.max_force).cpu()
                    if step
                    else torch.zeros(len(keep))
                )
                samples["eps"].append(term.eps[keep].cpu())
                samples["level"].append(term.level[keep].cpu())
                samples["env"].append(keep.cpu())
                samples["episode"].append(finished[keep].cpu())
                samples["t"].append((base.episode_length_buf[keep].float() * dt).cpu())
            step += 1
            actions = torch.zeros(n, base.action_manager.total_action_dim, device=base.device)
            for path, mask in groups:
                actions[mask] = loaded[path](obs[mask])
            push = term.applied_force_w.clone()  # what acts during this step
            command = command_term.command.clone()
            obs, rewards, dones, extras = env.step(actions)
            done_ids = dones.nonzero().flatten()
            signals.update(done_ids)
            # a done env's state is its next episode's start: judge this step from before the reset for those
            going = ~dones.bool()
            data = robot.data
            acc["ret"] += rewards
            acc["len"] += 1
            acc["lin"] += going * (command[:, :2] - data.root_lin_vel_b.torch[:, :2]).norm(dim=1)
            acc["yaw"] += going * (command[:, 2] - data.root_ang_vel_b.torch[:, 2]).abs()
            acc["cmd"] += command[:, :2].norm(dim=1)
            acc["nm"] += going * (signals.margin < near_miss) * dt
            acc["push"] += push.norm(dim=1)
            acc["ferr"] += going * (signals.force_hat - push).norm(dim=1)
            acc["fhat"] += going * signals.force_hat.norm(dim=1)
            min_margin = torch.where(going, torch.minimum(min_margin, signals.margin), min_margin)
            max_tilt = torch.where(going, torch.maximum(max_tilt, signals.tilt), max_tilt)
            min_height = torch.where(going, torch.minimum(min_height, signals.height), min_height)
            if not done_ids.numel():
                continue
            fell = (~extras["time_outs"].bool()) & dones.bool()
            fired = [base.termination_manager.get_term(t) for t in terms]
            for i in done_ids[live[done_ids]].tolist():
                label, _, e, level = blocks[int(block_of[i])]
                steps = max(acc["len"][i].item(), 1.0)
                moving = max(steps - 1.0, 1.0)  # the last step's state is the reset one
                out_rows.append(
                    {
                        "policy": label, "eps": e, "level": level, "ground": task, "terrain": names[i],
                        "row": rows[i], "env": i, "replica": i % replicas, "episode": int(finished[i]), "fell": int(fell[i]),
                        "ended_by": "+".join(t for t, f in zip(terms, fired, strict=True) if f[i]),
                        "length_s": steps * dt, "return": acc["ret"][i].item(),
                        "lin_err": acc["lin"][i].item() / moving, "yaw_err": acc["yaw"][i].item() / moving,
                        "cmd_speed": acc["cmd"][i].item() / steps,
                        "min_margin": min_margin[i].item(), "max_tilt_deg": math.degrees(max_tilt[i].item()),
                        "min_height": min_height[i].item(), "near_miss_s": acc["nm"][i].item(),
                        "mean_push_n": acc["push"][i].item() / steps,
                        "mean_force_err_n": acc["ferr"][i].item() / moving,
                        "mean_force_hat_n": acc["fhat"][i].item() / moving,
                    }
                )  # fmt: skip
            finished[done_ids] += 1
            for v in acc.values():
                v[done_ids] = 0.0
            min_margin[done_ids] = math.inf
            max_tilt[done_ids] = 0.0
            min_height[done_ids] = math.inf
        env.close()
    if record is not None:
        record.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(record, **{k: torch.cat(v).numpy() for k, v in samples.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        f.write(
            f"# task={task} physics={physics} seed={seed} commit={_commit()} replicas={replicas}\n"
        )
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {len(out_rows)} episodes to {output}")  # noqa: T201


if __name__ == "__main__":
    app()
