"""Headless evaluation of locomotion policies: return, falls, episode length, tracking errors, reward terms.

`strip` walks a policy across a runway -> pit -> runway strip (rigid, empty or sand-filled pit) on Newton and
reports crossing outcomes; `suite` runs the fixed strip conditions of the benchmark; `sim2sim` runs the same
Mixed-terrain protocol under one physics backend and compares with the other's results; `mixed` runs the
PPO/RMA/RWM benchmark policies through that protocol on one env.
"""

import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, cast

import cyclopts
import torch
import warp as wp
from tensordict import TensorDict

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand  # noqa: E402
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
from oamt.terrain.mixed import MixedTerrainImporter, column_sub_terrains  # noqa: E402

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


SIM2SIM_TASK = "Oamt-Bench-Mixed-AnymalD"
# (vx [m/s], vy [m/s], yaw rate [rad/s]); at <= 0.6 m/s for the duration a robot stays on its 8 m tile
TILE_COMMANDS = ((0.6, 0.0, 0.0), (-0.6, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 1.0))
TILE_DURATION_S = 5.0
# One coefficient per body and "max" combine on PhysX: PhysX otherwise multiplies the robot's 0.6 and the
# ground's 1.0 while MuJoCo takes the larger of the two, a hidden 0.6 vs 1.0 difference.
TILE_FRICTION = 0.6


# untyped: Isaac Lab's cfg annotations reject the None/union writes below
def tile_protocol_cfg(env_cfg, terrain_seed: int, seed: int, device: str) -> None:  # noqa: ANN001
    """One robot per (tile, command) of the Mixed terrain, everything random off, fixed terrain seed."""
    gen = env_cfg.scene.terrain.terrain_generator
    gen.seed = terrain_seed
    env_cfg.scene.num_envs = gen.num_rows * gen.num_cols * len(TILE_COMMANDS)
    env_cfg.seed = seed
    env_cfg.sim.device = device
    env_cfg.episode_length_s = TILE_DURATION_S + 1.0
    # the generator keeps its curriculum layout; only the level moves stop
    env_cfg.curriculum.terrain_levels = None
    for group in vars(env_cfg.observations).values():
        if group is not None:
            group.enable_corruption = False
    material = env_cfg.scene.terrain.physics_material  # shared with the compliant tiles
    material.static_friction = material.dynamic_friction = TILE_FRICTION
    material.friction_combine_mode = "max"
    env_cfg.sim.physics_material = material
    events = env_cfg.events
    events.physics_material.params["static_friction_range"] = (TILE_FRICTION, TILE_FRICTION)
    events.physics_material.params["dynamic_friction_range"] = (TILE_FRICTION, TILE_FRICTION)
    events.add_base_mass = events.base_com = events.base_external_force_torque = (
        events.push_robot
    ) = None
    events.reset_base.params["pose_range"] = {}
    events.reset_base.params["velocity_range"] = {}
    events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    command = env_cfg.commands.base_velocity
    command.resampling_time_range = (1.0e6, 1.0e6)
    command.heading_command = False
    command.rel_standing_envs = command.rel_heading_envs = 0.0
    for name in list(vars(env_cfg.rewards)):
        setattr(env_cfg.rewards, name, None)


def tile_rollout(
    env: RslRlVecEnvWrapper, policy: Callable[[TensorDict], torch.Tensor], seed: int
) -> list[dict[str, object]]:
    """Run `policy` for `TILE_DURATION_S` on an env built from `tile_protocol_cfg`; one record per robot."""
    base = cast(ManagerBasedRLEnv, env.unwrapped)
    terrain = cast(MixedTerrainImporter, base.scene.terrain)
    gen = terrain.cfg.terrain_generator
    assert gen is not None and terrain.terrain_origins is not None
    robot = base.scene["robot"]
    tile = torch.arange(base.num_envs, device=base.device) // len(TILE_COMMANDS)
    rows, cols = tile // gen.num_cols, tile % gen.num_cols
    terrain.terrain_levels[:], terrain.terrain_types[:] = rows, cols
    terrain.env_origins[:] = terrain.terrain_origins[rows, cols]
    commands = torch.tensor(TILE_COMMANDS, device=base.device).repeat(
        gen.num_rows * gen.num_cols, 1
    )
    base.reset(seed=seed)
    start_pos = robot.data.root_pos_w.torch - base.scene.env_origins
    command_term = cast(UniformVelocityCommand, base.command_manager.get_term("base_velocity"))
    command_term.vel_command_b[:] = commands
    base.obs_buf = base.observation_manager.compute()  # the reset observed the random commands
    obs = env.get_observations()
    alive = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    fall_time = torch.full((base.num_envs,), math.nan, device=base.device)
    lin_err = torch.zeros(base.num_envs, device=base.device)
    yaw_err = torch.zeros(base.num_envs, device=base.device)
    steps = torch.zeros(base.num_envs, device=base.device)
    with torch.inference_mode():
        for step in range(1, round(TILE_DURATION_S / base.step_dt) + 1):
            obs, _, dones, extras = env.step(policy(obs))
            terminated = dones.bool() & ~extras["time_outs"]
            fall_time[alive & terminated] = step * base.step_dt
            alive &= ~terminated
            data = robot.data
            lin_err += alive * (data.root_lin_vel_b.torch[:, :2] - commands[:, :2]).norm(dim=1)
            yaw_err += alive * (data.root_ang_vel_b.torch[:, 2] - commands[:, 2]).abs()
            steps += alive
    compliant = {(r, c): k for r, c, k in terrain.compliant_tiles}
    names = column_sub_terrains(gen)
    return [
        {
            "row": r,
            "col": c,
            "terrain": names[c],
            "stiffness": compliant.get((r, c)),
            "command": list(TILE_COMMANDS[n % len(TILE_COMMANDS)]),
            "start_pos": p,
            "fell": not math.isnan(t),
            "fall_time_s": None if math.isnan(t) else t,
            "lin_vel_err": e / max(s, 1.0),
            "yaw_rate_err": y / max(s, 1.0),
        }
        for n, (r, c, p, t, e, y, s) in enumerate(
            zip(
                rows.tolist(), cols.tolist(), start_pos.tolist(), fall_time.tolist(), lin_err.tolist(),
                yaw_err.tolist(), steps.tolist(), strict=True,
            )
        )
    ]  # fmt: skip


@app.command
def sim2sim(
    checkpoint: Path,
    out: Path,
    *,
    physics: Literal["ovphysx", "newton_mjwarp"] = "ovphysx",
    task: str = SIM2SIM_TASK,
    terrain_seed: int = 0,
    seed: int = 42,
    device: str = "cuda:0",
) -> None:
    """Run `checkpoint` on every tile of the Mixed terrain with fixed commands under `physics`.

    One robot per (tile, command), everything random off, fixed terrain seed. Writes `<out>/<physics>.json` and
    prints the comparison against every other backend's file in `out`, per terrain type and stiffness level.
    """
    env_cfg, agent_cfg = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}"]
    )
    agent_cfg = cast(
        RslRlOnPolicyRunnerCfg, handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    )
    tile_protocol_cfg(env_cfg, terrain_seed, seed, device)
    agent_cfg.device = device  # the runner is built on this; keep it with the env

    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(checkpoint), map_location=device)
        records = tile_rollout(env, runner.get_inference_policy(device), seed)
        env.close()

    result: dict[str, object] = {
        "physics": physics,
        "checkpoint": str(checkpoint.resolve()),
        "protocol": {
            "task": task,
            "commands": TILE_COMMANDS,
            "duration_s": TILE_DURATION_S,
            "friction": TILE_FRICTION,
            "terrain_seed": terrain_seed,
            "seed": seed,
        },
        "records": records,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{physics}.json").write_text(json.dumps(result, indent=1))
    saved = json.loads((out / f"{physics}.json").read_text())  # tuples became lists
    for other in sorted(out.glob("*.json")):
        if other.name == f"{physics}.json":
            continue
        theirs = json.loads(other.read_text())
        if (theirs.get("checkpoint"), theirs.get("protocol")) != (
            saved["checkpoint"],
            saved["protocol"],
        ):
            print(f"skipping {other.name}: different checkpoint or protocol")  # noqa: T201  # CLI report
            continue
        _print_sim2sim(theirs, saved)


def _tile_group(record: dict[str, object]) -> str:
    k = record["stiffness"]
    if k is None:
        return str(record["terrain"])
    return f"compliant k={k:.0e}" if cast(float, k) > 0 else "compliant rigid"


def group_stats(records: list[dict[str, object]]) -> dict[str, tuple[float, float, float]]:
    """Fall rate and mean lin/yaw tracking errors over robots that did not fall, per group and over "all"."""
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in records:
        groups[_tile_group(r)].append(r)
        groups["all"].append(r)
    stats = {}
    for name, rs in groups.items():
        upright = [r for r in rs if not r["fell"]]
        lin = sum(cast(float, r["lin_vel_err"]) for r in upright) / max(len(upright), 1)
        yaw = sum(cast(float, r["yaw_rate_err"]) for r in upright) / max(len(upright), 1)
        stats[name] = (1.0 - len(upright) / len(rs), lin, yaw)
    return stats


def _print_sim2sim(a: dict[str, object], b: dict[str, object]) -> None:
    """Fall rate and mean tracking errors (over robots that did not fall) per group, `a` / `b`."""
    records = [cast(list[dict[str, object]], result["records"]) for result in (a, b)]
    stats_a, stats_b = group_stats(records[0]), group_stats(records[1])
    n = Counter(_tile_group(r) for r in records[0]) + Counter({"all": len(records[0])})
    lines = [
        f"{a['physics']}/{b['physics']}; tracking errors over robots that did not fall",
        f"{'group':>24} {'n':>4}   {'fell':>11}   {'lin err m/s':>11}   {'yaw err rad/s':>13}",
    ]
    for name in sorted(stats_a.keys() & stats_b.keys(), key=lambda g: (g == "all", g)):
        cells = [f"{x:5.2f}/{y:<5.2f}" for x, y in zip(stats_a[name], stats_b[name], strict=True)]
        lines.append(f"{name:>24} {n[name]:>4}   {cells[0]:>11}   {cells[1]:>11}   {cells[2]:>13}")
    print("\n".join(lines))  # noqa: T201  # CLI report


# policy kind -> task whose runner loads it; `ppo` also loads RWM checkpoints (actor only)
POLICY_KINDS = {
    "ppo": "Oamt-Bench-Mixed-AnymalD",
    "rma": "Oamt-Bench-Mixed-Rma-Adapt-AnymalD",
    "rma-oracle": "Oamt-Bench-Mixed-Rma-AnymalD",
}


def parse_policy(spec: str) -> tuple[str, str, Path]:
    """`label=kind:path` -> (label, kind, path)."""
    label, sep, rest = spec.partition("=")
    kind, colon, path = rest.partition(":")
    if not (sep and colon and label and path) or kind not in POLICY_KINDS:
        raise ValueError(
            f"expected label=kind:path with kind in {sorted(POLICY_KINDS)}, got {spec!r}"
        )
    return label, kind, Path(path)


@app.command
def mixed(
    policies: list[str],
    *,
    out: Path,  # keyword: cyclopts would read a trailing positional path as one more policy
    physics: Literal["ovphysx", "newton_mjwarp"] = "ovphysx",
    env_task: str = "Oamt-Bench-Mixed-Rma-Adapt-AnymalD",
    terrain_seed: int = 0,
    seed: int = 42,
    device: str = "cuda:0",
) -> None:
    """Run every policy (`label=kind:path`, kind in `POLICY_KINDS`) through the Mixed per-tile protocol on one env.

    `env_task`'s env must hold every observation group the policies read. Writes `<out>/<physics>.json` and prints
    fall rate and lin tracking error (over robots that did not fall) per group and policy.
    """
    specs = [parse_policy(p) for p in policies]
    labels = [label for label, _, _ in specs]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError(f"expected at least one policy and unique labels, got {labels}")
    env_cfg, _ = resolve_task_config(
        env_task, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}"]
    )
    tile_protocol_cfg(env_cfg, terrain_seed, seed, device)
    results: dict[str, dict[str, object]] = {}
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(cast(ManagerBasedRLEnv, gym.make(env_task, cfg=env_cfg)))
        for label, kind, path in specs:
            _, agent_cfg = resolve_task_config(
                POLICY_KINDS[kind], "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}"]
            )
            agent_cfg = cast(
                RslRlOnPolicyRunnerCfg,
                handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version()),
            )
            agent_cfg.device = device
            env.clip_actions = (
                agent_cfg.clip_actions
            )  # each policy's own; the wrapper clips in step
            runner = create_rsl_rl_runner(env, agent_cfg)
            # phase 2 needs student and teacher; the others only the actor (RWM saves its dynamics too)
            runner.load(
                str(path), load_cfg=None if kind == "rma" else {"actor": True}, map_location=device
            )
            results[label] = {
                "kind": kind,
                "checkpoint": str(path.resolve()),
                "records": tile_rollout(env, runner.get_inference_policy(device), seed),
            }
        env.close()

    result = {
        "physics": physics,
        "protocol": {
            "task": env_task,
            "commands": TILE_COMMANDS,
            "duration_s": TILE_DURATION_S,
            "friction": TILE_FRICTION,
            "terrain_seed": terrain_seed,
            "seed": seed,
        },
        "policies": results,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{physics}.json").write_text(json.dumps(result, indent=1))

    stats = {
        label: group_stats(cast(list[dict[str, object]], r["records"]))
        for label, r in results.items()
    }
    groups = sorted(next(iter(stats.values())), key=lambda g: (g == "all", g))
    w = max(16, *(len(label) + 1 for label in stats))
    lines = [
        f"{physics}; fell / lin err m/s (over robots that did not fall)",
        f"{'group':>24}" + "".join(f"{label:>{w}}" for label in stats),
    ]
    for g in groups:
        lines.append(
            f"{g:>24}" + "".join(f"{s[g][0]:>{w - 8}.2f}{s[g][1]:>8.3f}" for s in stats.values())
        )
    print("\n".join(lines))  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
