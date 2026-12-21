"""Search the latent offset of the RMA controller on one arena ground without gradients.

    uv run experiments/headroom/l/latent_search.py <ground> [--seed 8401] [--generations 24]
    uv run experiments/headroom/l/latent_search.py pick <ground> [--seed 8401]     (one of 17 fixed offsets)

An evolution strategy on the 8 numbers added to the adaptation module's latent. Every generation resets the 16 robots,
gives each its own offset (8 mirrored pairs around the current one) and walks them for `--steps` control steps without
action noise; a robot's score is its summed training reward, fall penalty included. The offset moves along the pairs'
rank differences. Real steps: 16 x steps x generations (192,000 by default, the 500-iteration PPO budget).

Writes `logs/headroom_l/search/<ground>_s<seed>/`: `search.json` (every generation), an export of the offset at the
generations of `--keep`, and `policies.yaml`, the benchmark manifest of those exports.
"""

import json
import sys
from pathlib import Path
from typing import cast

import cyclopts
import torch
import warp as wp
import yaml

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli.eval import task_cfgs  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
from policies import CONDITIONS, FORGOT  # noqa: E402
from update_export import build, write  # noqa: E402

app = cyclopts.App(help=__doc__)


def walk(env, actor, tried: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN001
    """Reset, walk every robot with its own latent offset and no action noise; summed reward and falls per robot."""
    scores = torch.zeros(env.num_envs, device=tried.device)
    falls = torch.zeros(env.num_envs, device=tried.device)
    with torch.inference_mode():
        obs, _ = env.reset()
        for _ in range(steps):
            latent = actor.phi(obs["history"]) + tried
            policy_obs = actor.obs_normalizer(obs["policy"])
            actions = actor.mlp(torch.cat((policy_obs, latent), dim=-1))
            obs, rewards, dones, extras = env.step(actions)
            scores += rewards
            falls += dones.bool() & ~extras["time_outs"].bool()
    return scores, falls


def manifest(out: Path, ground: str, arm: str, seed: int, keep: tuple[int, ...], steps: int) -> None:
    policies = [
        {
            "method": f"l_{ground}_{arm}_gen{generation}",
            "train_seed": seed,
            "robot": "AnymalD",
            "checkpoint": str(out / f"gen{generation}.pt"),
            "conditions": CONDITIONS[ground] + (FORGOT if generation == max(keep) else []),
            "adapted_on": ground,
            "arm": f"latent_{arm}",
            "real_steps": generation * steps,
        }
        for generation in keep
    ]
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))


@app.command
def pick(
    ground: str,
    *,
    seed: int = 8401,
    generations: int = 24,
    steps: int = 470,
    size: float = 1.0,
    keep: tuple[int, ...] = (3, 8, 24),
    start: Path = Path("logs/ck/rough/random_rma/model_999.pt"),
    device: str = "cuda:0",
) -> None:
    """Pick one of 17 fixed offsets: none, and plus or minus `size` along each latent axis.

    17 robots, one candidate each; every generation resets them and moves each candidate to the next robot, so no
    candidate keeps one robot's place and commands. A candidate's score is its mean summed training reward so far.
    Real steps: 17 x steps x generations (191,760 by default). Writes `logs/headroom_l/pick/<ground>_s<seed>/`.
    """
    out = Path(f"logs/headroom_l/pick/{ground}_s{seed}")
    if (out / "policies.yaml").exists():
        print(f"done already: {out}")  # noqa: T201  # CLI report
        return
    out.mkdir(parents=True, exist_ok=True)
    name = "ice" if ground == "slab" else ground
    task = f"Oamt-Arena-{name.title()}-AnymalD-RmaUpdate"
    overrides = ("env.arena.friction=0.8",) if ground == "slab" else ()
    env_cfg, agent_cfg = task_cfgs(task, None, device, overrides)
    loaded = torch.load(start, map_location="cpu", weights_only=False)
    actor = build(loaded["teacher_state_dict"])
    actor.load_start(loaded)
    axes = torch.eye(actor.latent_dim)
    candidates = torch.cat((torch.zeros(1, actor.latent_dim), size * axes, -size * axes)).to(device)
    env_cfg.scene.num_envs = len(candidates)
    env_cfg.seed = seed
    log: list[dict[str, object]] = []
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        torch.manual_seed(seed)
        actor = actor.to(device).eval()
        total = torch.zeros(len(candidates), device=device)
        fallen = torch.zeros(len(candidates), device=device)
        for generation in range(1, generations + 1):
            order = torch.arange(len(candidates), device=device).roll(generation)  # the candidate of each robot
            scores, falls = walk(env, actor, candidates[order], steps)
            total[order] += scores
            fallen[order] += falls
            best = int(total.argmax())
            log.append(
                {
                    "generation": generation,
                    "real_steps": generation * steps * env.num_envs,
                    "best": best,
                    "offset": candidates[best].tolist(),
                    "mean_scores": (total / generation).tolist(),
                    "falls": fallen.tolist(),
                }
            )
            print(json.dumps(log[-1]), flush=True)  # noqa: T201  # progress
            if generation in keep:
                with torch.no_grad():
                    actor.latent_offset.copy_(candidates[best])
                write(actor.cpu(), out / f"gen{generation}.pt")
                actor.to(device)
        env.close()
    (out / "search.json").write_text(json.dumps(log, indent=1))
    manifest(out, ground, "pick", seed, keep, steps * len(candidates))


@app.default
def main(
    ground: str,
    *,
    seed: int = 8401,
    generations: int = 24,
    steps: int = 500,
    sigma: float = 0.3,
    rate: float = 0.3,
    keep: tuple[int, ...] = (3, 8, 24),
    start: Path = Path("logs/ck/rough/random_rma/model_999.pt"),
    device: str = "cuda:0",
) -> None:
    """Run the search.

    Args:
        ground: `slab` (ice of friction 0.8) or an arena ground.
        seed: Learner seed.
        generations: Number of generations.
        steps: Control steps a generation walks.
        sigma: Standard deviation of the offsets tried around the current one.
        rate: Step of the offset along the mean rank-weighted perturbation.
        keep: Generations after which the offset is exported.
        start: RMA phase-2 checkpoint.
        device: Simulation and policy device.
    """
    out = Path(f"logs/headroom_l/search/{ground}_s{seed}")
    if (out / "policies.yaml").exists():
        print(f"done already: {out}")  # noqa: T201  # CLI report
        return
    out.mkdir(parents=True, exist_ok=True)
    name = "ice" if ground == "slab" else ground
    task = f"Oamt-Arena-{name.title()}-AnymalD-RmaUpdate"
    overrides = ("env.arena.friction=0.8",) if ground == "slab" else ()
    env_cfg, agent_cfg = task_cfgs(task, None, device, overrides)
    env_cfg.scene.num_envs = 16
    env_cfg.seed = seed
    loaded = torch.load(start, map_location="cpu", weights_only=False)
    actor = build(loaded["teacher_state_dict"])
    actor.load_start(loaded)
    log: list[dict[str, object]] = []
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        torch.manual_seed(seed)
        actor = actor.to(device).eval()
        pairs = env.num_envs // 2
        offset = torch.zeros(actor.latent_dim, device=device)
        for generation in range(1, generations + 1):
            noise = sigma * torch.randn(pairs, actor.latent_dim, device=device)
            tried = offset + torch.cat((noise, -noise))
            scores, falls = walk(env, actor, tried, steps)
            # centred ranks in [-0.5, 0.5]: the step does not depend on the size of a fall's penalty
            ranks = scores.argsort().argsort().float() / (env.num_envs - 1) - 0.5
            step = ((ranks[:pairs] - ranks[pairs:])[:, None] * noise).mean(dim=0) / sigma
            offset = offset + rate * step
            log.append(
                {
                    "generation": generation,
                    "real_steps": generation * steps * env.num_envs,
                    "mean_score": scores.mean().item(),
                    "falls": int(falls.sum().item()),
                    "offset": offset.tolist(),
                }
            )
            print(json.dumps(log[-1]), flush=True)  # noqa: T201  # progress
            if generation in keep:
                with torch.no_grad():
                    actor.latent_offset.copy_(offset)
                write(actor.cpu(), out / f"gen{generation}.pt")
                actor.to(device)
        env.close()
    (out / "search.json").write_text(json.dumps(log, indent=1))
    manifest(out, ground, "search", seed, keep, steps * 16)


if __name__ == "__main__":
    app()
