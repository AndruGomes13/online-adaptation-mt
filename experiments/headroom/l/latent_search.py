"""Search the latent offset of the RMA controller on one arena ground without gradients.

    uv run experiments/headroom/l/latent_search.py <ground> [--seed 8401] [--generations 24]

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
            scores = torch.zeros(env.num_envs, device=device)
            falls = torch.zeros(env.num_envs, device=device)
            with torch.inference_mode():
                obs, _ = env.reset()
                for _ in range(steps):
                    latent = actor.phi(obs["history"]) + tried
                    policy_obs = actor.obs_normalizer(obs["policy"])
                    actions = actor.mlp(torch.cat((policy_obs, latent), dim=-1))
                    obs, rewards, dones, extras = env.step(actions)
                    scores += rewards
                    falls += dones.bool() & ~extras["time_outs"].bool()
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
    policies = [
        {
            "method": f"l_{ground}_search_gen{generation}",
            "train_seed": seed,
            "robot": "AnymalD",
            "checkpoint": str(out / f"gen{generation}.pt"),
            "conditions": CONDITIONS[ground] + (FORGOT if generation == max(keep) else []),
            "adapted_on": ground,
            "arm": "latent_search",
            "real_steps": generation * steps * 16,
        }
        for generation in keep
    ]
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))


if __name__ == "__main__":
    app()
