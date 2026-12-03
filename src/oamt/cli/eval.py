"""Headless evaluation of locomotion policies: return, falls, episode length, tracking errors, reward terms.

`strip` walks a policy across a runway -> pit -> runway strip (rigid, empty or sand-filled pit) on Newton and
reports crossing outcomes; `suite` runs the fixed strip conditions of the benchmark.
"""

import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast

import cyclopts
import torch
import warp as wp
from tensordict import TensorDict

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
from oamt.sand.mpm import SandCfg, reset_sand_solver, sand_diverged  # noqa: E402
from oamt.strip.env import StripVelocityCommand, build_env_cfg  # noqa: E402
from oamt.strip.layout import StripLayout  # noqa: E402
from oamt.strip.metrics import METRICS, OUTCOMES, CrossingTracker, aggregate  # noqa: E402
from oamt.strip.scene import Ground, strip_sand_cfg  # noqa: E402

if TYPE_CHECKING:  # only named in a cast; keeps the plain eval from loading Newton internals
    from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData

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
        overrides: Extra `key=value` config overrides; repeat the flag.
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


STRIP_TASK = "Oamt-Bench-Flat-AnymalD"


@app.command
def strip(
    checkpoint: Path,
    output: Path,
    *,
    task: str = STRIP_TASK,
    ground: Ground = "flat",
    physics: str = "newton_mjwarp",
    pit_length: float = 2.0,
    pit_width: float = 1.2,
    pit_depth: float = 0.10,
    ramp_length: float = 0.3,
    side_ramp_length: float = 0.0,
    spawn_gap: float = 1.5,
    finish_margin: float = 0.5,
    friction: float = SandCfg.friction,
    density: float = SandCfg.density,
    voxel_size: float = SandCfg.voxel_size,
    speeds: Annotated[tuple[float, ...], cyclopts.Parameter(consume_multiple=True)] = (
        0.25,
        0.5,
        0.75,
        1.0,
    ),
    repeats: int = 4,
    max_time: float = 30.0,
    num_envs: int = 16,
    seed: int = 42,
    device: str = "cuda:0",
) -> None:
    """Walk `checkpoint` across the strip at each speed `repeats` times and write the outcomes to `output`.

    Crossings run in batches of up to `num_envs` parallel envs. With sand, envs share one MPM grid, so a blow-up
    in one grows the grid until the GPU runs out of memory: run sand crossings with `--num-envs 1`. The env is
    `task`'s, including its physics preset (the benchmark tasks use the rough preset's MuJoCo-Warp settings).
    """
    layout = StripLayout(
        pit_length=pit_length,
        pit_width=pit_width,
        pit_depth=pit_depth,
        ramp_length=ramp_length,
        side_ramp_length=side_ramp_length,
        spawn_gap=spawn_gap,
        finish_margin=finish_margin,
    )
    sand = strip_sand_cfg(layout, voxel_size=voxel_size, friction=friction, density=density)
    crossing_speeds = [speed for speed in speeds for _ in range(repeats)]
    timeouts = [
        min(3.0 * (layout.finish_x - layout.spawn_x) / speed, max_time) for speed in crossing_speeds
    ]
    batch = min(num_envs, len(crossing_speeds))

    env_cfg, agent_cfg = build_env_cfg(task, layout, sand, ground, batch, max_time + 5.0, physics)
    agent_cfg = cast(
        RslRlOnPolicyRunnerCfg, handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    )
    env_cfg.seed = seed
    env_cfg.sim.device = device
    agent_cfg.device = device  # the runner is built on this; keep it with the env
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            ManagerBasedRLEnv(cfg=env_cfg), clip_actions=agent_cfg.clip_actions
        )
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device)
        records: list[dict[str, object]] = []
        for b, start in enumerate(range(0, len(crossing_speeds), batch)):
            chunk_speeds = crossing_speeds[start : start + batch]
            chunk_timeouts = timeouts[start : start + batch]
            # the last batch fills its spare envs with copies, then drops them
            pad = batch - len(chunk_speeds)
            batch_records = _run_crossings(
                env,
                policy,
                layout,
                ground != "flat",
                chunk_speeds + chunk_speeds[-1:] * pad,
                chunk_timeouts + chunk_timeouts[-1:] * pad,
                seed + b,
            )
            records += batch_records[: len(chunk_speeds)]
        env.close()

    rows = aggregate(records)
    columns = ["speed", *(f"{o}_rate" for o in OUTCOMES), *METRICS]
    widths = [max(12, len(c)) for c in columns]
    print("  ".join(f"{c:>{w}}" for c, w in zip(columns, widths, strict=True)))  # noqa: T201  # CLI report
    for row in rows:
        print("  ".join(f"{row[c]:>{w}.3f}" for c, w in zip(columns, widths, strict=True)))  # noqa: T201
    result = {
        "checkpoint": str(checkpoint.resolve()),
        "task": task,
        "physics": physics,
        "ground": ground,
        "layout": asdict(layout),
        "sand": asdict(sand) if ground == "sand" else None,
        "seed": seed,
        "created": datetime.now().isoformat(timespec="seconds"),
        "aggregate": rows,
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # undefined metrics: NaN -> null
    strict = json.loads(json.dumps(result), parse_constant=lambda _: None)
    output.write_text(json.dumps(strict, indent=2, allow_nan=False))


def _run_crossings(
    env: RslRlVecEnvWrapper,
    policy: Callable[[TensorDict], torch.Tensor],
    layout: StripLayout,
    sunken: bool,
    speeds: list[float],
    timeouts: list[float],
    seed: int,
) -> list[dict[str, object]]:
    """One crossing per env from a full reset."""
    base = cast(ManagerBasedRLEnv, env.unwrapped)
    robot = base.scene["robot"]
    sand = base.scene.deformable_objects.get("sand")
    particles = cast("MPMObjectData", sand.data) if sand is not None else None
    feet, _ = robot.find_bodies(".*FOOT")
    origins = base.scene.env_origins
    tracker = CrossingTracker(
        layout,
        torch.tensor(speeds, device=base.device),
        torch.tensor(timeouts, device=base.device),
        base.step_dt,
        mass=float(robot.data.body_mass.torch[0].sum()),
        sunken=sunken,
    )
    cast(StripVelocityCommand, base.command_manager.get_term("base_velocity")).set_speeds(speeds)
    base.reset(seed=seed)  # samples the commands with the new speeds
    obs = env.get_observations()
    if sand is not None:
        reset_sand_solver()
    steps = math.ceil(max(timeouts) / base.step_dt) + 1
    with torch.inference_mode():
        for step in range(1, steps + 1):
            obs, *_ = env.step(policy(obs))
            data = robot.data
            tracker.update(
                step * base.step_dt,
                data.root_pos_w.torch - origins,
                data.root_lin_vel_b.torch,
                data.projected_gravity_b.torch,
                data.body_pos_w.torch[:, feet] - origins[:, None],
                (data.applied_torque.torch * data.joint_vel.torch).abs().sum(dim=1),
                None
                if particles is None
                else sand_diverged(particles.particle_pos_w.torch, particles.particle_vel_w.torch),
            )
            if tracker.done:
                break
    return tracker.records()


# v2: the fall height is measured from the pit floor and the strip runs under the rough task's Newton preset
# (pyramidal cone, impratio 1), so v1 results from the old repo are not comparable.
SUITE_VERSION = 2
# Every setting is spelled out so a change of the `strip` defaults does not change the suite; change the
# conditions only together with SUITE_VERSION so results stay comparable across methods.
SUITE_COMMON = [
    "--pit-length", "2.0", "--pit-width", "1.2", "--ramp-length", "0.3", "--side-ramp-length", "0.0",
    "--density", "1600", "--voxel-size", "0.02", "--speeds", "0.25", "0.5", "0.75", "1.0",
    "--spawn-gap", "1.5", "--finish-margin", "0.5", "--physics", "newton_mjwarp",
    "--repeats", "4", "--max-time", "30", "--seed", "42",
]  # fmt: skip
SUITE = {
    "flat": ["--ground", "flat", "--num-envs", "16", "--pit-depth", "0.10", "--friction", "0.6"],
    # one sand condition keeps a run near an hour (a sand crossing takes up to ~5 min): deep, firm sand
    "firm_20cm": ["--ground", "sand", "--num-envs", "1", "--pit-depth", "0.20", "--friction", "0.9"],
}  # fmt: skip


@app.command
def suite(
    checkpoint: Path,
    label: str,
    *,
    task: str = STRIP_TASK,
    out_root: Path = Path("logs/strip_suite"),
) -> None:
    """Run `checkpoint` through every suite condition into `<out_root>/v<SUITE_VERSION>/<label>/`.

    Each condition runs `strip` in its own process (one simulation per process); a condition whose result file
    exists is skipped, so a re-run resumes after a crash.
    """
    out_dir = out_root / f"v{SUITE_VERSION}" / label
    summary = {}
    for condition, args in SUITE.items():
        out = out_dir / f"{condition}.json"
        if not out.exists():
            cmd = [
                sys.executable,
                "-m",
                "oamt.cli.eval",
                "strip",
                str(checkpoint),
                str(out),
                "--task",
                task,
            ]
            subprocess.run([*cmd, *SUITE_COMMON, *args], check=True)
        rows = json.loads(out.read_text())["aggregate"]
        summary[condition] = {
            k: sum(r[k] for r in rows) / len(rows) for k in ("crossed_rate", "fell_rate")
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for condition, rates in summary.items():
        line = (
            f"{condition:>12}  crossed {rates['crossed_rate']:.2f}  fell {rates['fell_rate']:.2f}"
        )
        print(line)  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
