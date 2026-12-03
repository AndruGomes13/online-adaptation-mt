"""Headless evaluation of locomotion policies: return, falls, episode length, tracking errors, reward terms."""

import json
from pathlib import Path
from typing import cast

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from rsl_rl.models import MLPModel  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli._rsl_rl import create_rsl_rl_runner  # noqa: E402

app = cyclopts.App(help=__doc__)


@torch.inference_mode()
def rollout(env: RslRlVecEnvWrapper, policy: MLPModel, num_steps: int) -> dict[str, object]:
    base = cast(ManagerBasedRLEnv, env.unwrapped)
    robot = base.scene["robot"]
    num_envs = base.num_envs
    obs = env.get_observations()
    ep_return = torch.zeros(num_envs, device=base.device)
    ep_length = torch.zeros(num_envs, device=base.device)
    returns: list[float] = []
    lengths: list[float] = []
    falls = 0
    lin_err = ang_err = 0.0
    term_sums: dict[str, float] = {}
    for _ in range(num_steps):
        command = base.command_manager.get_command("base_velocity")
        lin_err += (
            torch.norm(command[:, :2] - robot.data.root_lin_vel_b.torch[:, :2], dim=1).sum().item()
        )
        ang_err += torch.abs(command[:, 2] - robot.data.root_ang_vel_b.torch[:, 2]).sum().item()
        obs, rewards, dones, extras = env.step(policy(obs))
        policy.reset(dones)
        ep_return += rewards
        ep_length += 1
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) == 0:
            continue
        falls += int((~extras["time_outs"][done_ids]).sum().item())
        returns.extend(ep_return[done_ids].tolist())
        lengths.extend(ep_length[done_ids].tolist())
        ep_return[done_ids] = 0.0
        ep_length[done_ids] = 0.0
        for key, value in extras.get("log", {}).items():
            if key.startswith("Episode_Reward/"):
                term = key.split("/", 1)[1]
                term_sums[term] = term_sums.get(term, 0.0) + float(value) * len(done_ids)
    n = max(len(returns), 1)
    samples = num_steps * num_envs
    returns_t = torch.tensor(returns) if returns else torch.zeros(1)
    return {
        "num_episodes": len(returns),
        "mean_return": returns_t.mean().item(),
        "std_return": returns_t.std().item() if len(returns) > 1 else 0.0,
        "mean_episode_length_s": sum(lengths) / n * base.step_dt,
        "fall_rate": falls / n,
        "lin_vel_xy_tracking_error_mps": lin_err / samples,
        "ang_vel_z_tracking_error_radps": ang_err / samples,
        "episode_reward_terms": {k: v / n for k, v in sorted(term_sums.items())},
    }


@app.default
def main(
    task: str,
    policies: list[str],
    *,
    num_envs: int = 1024,
    episodes_per_env: int = 2,
    seed: int = 42,
    physics: str = "ovphysx",
    device: str = "cuda:0",
    output: Path | None = None,
    overrides: tuple[str, ...] = (),
) -> None:
    """Evaluate checkpoints in one task, same seed for every policy.

    Args:
        task: Gym task id whose environment (terrain, rewards, randomization) is used.
        policies: `label=path/to/model_N.pt`, one per policy.
        num_envs: Parallel environments.
        episodes_per_env: Full-length episodes worth of steps per environment.
        seed: Environment and torch seed.
        physics: Backend preset name, e.g. `ovphysx` or `newton_mjwarp`.
        device: Simulation and policy device.
        output: JSON file for the results.
        overrides: Extra `key=value` config override, repeat the flag per value, e.g. `env.scene.terrain.stiffness=[2500.0]`.
    """
    # Explicit overrides: with None the resolver parses sys.argv, which holds cyclopts options.
    env_cfg, agent_cfg = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}", *overrides]
    )
    # Isaac Lab 3.0.0 writes rsl_rl 5 model configs; this rewrites them for the installed rsl_rl 6.
    agent_cfg = cast(
        RslRlOnPolicyRunnerCfg, handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    )
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    env_cfg.sim.device = device
    agent_cfg.device = device  # the runner is built on this; keep it with the env
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        num_steps = int(env.unwrapped.max_episode_length) * episodes_per_env
        results: dict[str, dict[str, object]] = {}
        for entry in policies:
            label, path = entry.split("=", 1)
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(path, map_location=device)
            torch.manual_seed(seed)
            env.reset()
            results[label] = {
                "checkpoint": str(Path(path).resolve()),
                **rollout(env, runner.get_inference_policy(device), num_steps),
            }
        env.close()

    header = f"{'policy':<16}{'return':>10}{'fall rate':>11}{'ep len [s]':>12}{'v_xy err':>10}{'w_z err':>10}"
    lines = [header, "-" * len(header)]
    for label, r in results.items():
        lines.append(
            f"{label:<16}{r['mean_return']:>10.2f}{r['fall_rate']:>11.3f}{r['mean_episode_length_s']:>12.2f}"
            f"{r['lin_vel_xy_tracking_error_mps']:>10.3f}{r['ang_vel_z_tracking_error_radps']:>10.3f}"
        )
    print("\n".join(lines))  # noqa: T201  # CLI report
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {"task": task, "num_envs": num_envs, "num_steps": num_steps, "results": results},
                indent=2,
            )
        )
