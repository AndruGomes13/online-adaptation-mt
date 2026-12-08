"""Headless evaluation of locomotion policies: return, falls, episode length, tracking errors, episode means.

The default command rolls out any registered task; `sim2sim` runs the same Mixed-terrain protocol under one
physics backend and compares with the other's results. Strip crossings are `oamt-strip`.
"""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Literal, cast

import cyclopts
import torch
import warp as wp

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
from oamt.cli._rsl_rl import check_overrides, create_rsl_rl_runner  # noqa: E402
from oamt.terrain.mixed import MixedTerrainImporter, column_sub_terrains  # noqa: E402

REWARD = "Episode_Reward/"
app = cyclopts.App(help=__doc__)


class EpisodeMeans:
    """Means over the finished episodes of an env's `extras["log"]`, whose entries are means over a step's resets.

    Skipped: entries about every env (`Episode_Termination/`, `Curriculum/`), non-scalars, and NaNs (undefined for
    every reset). An env that reports its episodes (`episode_log`) has its entries taken from those instead.
    """

    SKIPPED = ("Episode_Termination/", "Curriculum/")

    def __init__(self) -> None:
        self.sums: defaultdict[str, float] = defaultdict(float)
        self.counts: defaultdict[str, int] = defaultdict(int)

    def add(self, log: dict[str, object], num_episodes: int) -> None:
        for key, value in log.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                value = value.item()
            if (
                key.startswith(self.SKIPPED)
                or not isinstance(value, int | float)
                or math.isnan(value)
            ):
                continue
            self.sums[key] += value * num_episodes
            self.counts[key] += num_episodes

    def means(self) -> dict[str, float]:
        return {key: self.sums[key] / self.counts[key] for key in sorted(self.sums)}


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
    terms = base.termination_manager.active_terms
    # episodes each term ended: terms firing together each count, so the shares may sum past 1
    ended_by = dict.fromkeys(terms, 0)
    lin_err = ang_err = 0.0
    episodes = EpisodeMeans()
    # one record per finished episode, from envs that report them (strip crossings, Mixed tiles)
    records: list[dict[str, object]] = []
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
        for term in terms:
            ended_by[term] += int(base.termination_manager.get_term(term)[done_ids].sum().item())
        returns.extend(ep_return[done_ids].tolist())
        lengths.extend(ep_length[done_ids].tolist())
        ep_return[done_ids] = 0.0
        ep_length[done_ids] = 0.0
        episodes.add(extras.get("log", {}), len(done_ids))
        records.extend(extras.get("episodes", []))
    n = max(len(returns), 1)
    samples = num_steps * num_envs
    returns_t = torch.tensor(returns) if returns else torch.zeros(1)
    episode_log = getattr(base, "episode_log", None)
    means = episodes.means() | (episode_log(records) if records and episode_log else {})
    return {
        "num_episodes": len(returns),
        "mean_return": returns_t.mean().item(),
        "std_return": returns_t.std().item() if len(returns) > 1 else 0.0,
        "mean_episode_length_s": sum(lengths) / n * base.step_dt,
        "fall_rate": falls / n,
        "lin_vel_xy_tracking_error_mps": lin_err / samples,
        "ang_vel_z_tracking_error_radps": ang_err / samples,
        "episode_reward_terms": {
            k.removeprefix(REWARD): v for k, v in means.items() if k.startswith(REWARD)
        },
        "episode_metrics": {k: v for k, v in means.items() if not k.startswith(REWARD)}
        | {f"Termination/{term}": count / n for term, count in ended_by.items()},
    }


@app.default
def main(
    task: str,
    policies: list[str],
    *,
    num_envs: int = 1024,
    episodes_per_env: int = 2,
    seed: int = 42,
    physics: str | None = None,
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
        physics: Backend preset name, e.g. `ovphysx` or `newton_mjwarp`; the task's own by default.
        device: Simulation and policy device.
        output: JSON file for the results.
        overrides: Extra `key=value` config overrides; repeat the flag.
    """
    # Explicit overrides: with None the resolver parses sys.argv, which holds cyclopts options.
    env_cfg, agent_cfg = resolve_task_config(
        task,
        "rsl_rl_cfg_entry_point",
        overrides=[*([f"physics={physics}"] if physics is not None else []), *overrides],
    )
    check_overrides(env_cfg, agent_cfg, overrides)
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
    lines.append("")
    for label, r in results.items():
        metrics = cast("dict[str, float]", r["episode_metrics"])
        lines.extend(f"{label:<16}{value:>10.3f}  {key}" for key, value in metrics.items())
    print("\n".join(lines))  # noqa: T201  # CLI report
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {"task": task, "num_envs": num_envs, "num_steps": num_steps, "results": results},
                indent=2,
            )
        )


SIM2SIM_TASK = "Oamt-Bench-Mixed-AnymalD"
# (vx [m/s], vy [m/s], yaw rate [rad/s]); at <= 0.6 m/s for the duration a robot stays on its 8 m tile
SIM2SIM_COMMANDS = ((0.6, 0.0, 0.0), (-0.6, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 1.0))
SIM2SIM_DURATION_S = 5.0
# One coefficient per body and "max" combine on PhysX: PhysX otherwise multiplies the robot's 0.6 and the
# ground's 1.0 while MuJoCo takes the larger of the two, a hidden 0.6 vs 1.0 difference.
SIM2SIM_FRICTION = 0.6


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
    gen = env_cfg.scene.terrain.terrain_generator
    gen.seed = terrain_seed
    num_tiles = gen.num_rows * gen.num_cols
    env_cfg.scene.num_envs = num_tiles * len(SIM2SIM_COMMANDS)
    env_cfg.seed = seed
    env_cfg.sim.device = device
    agent_cfg.device = device  # the runner is built on this; keep it with the env
    env_cfg.episode_length_s = SIM2SIM_DURATION_S + 1.0
    # the generator keeps its curriculum layout; only the level moves stop
    env_cfg.curriculum.terrain_levels = None
    env_cfg.observations.policy.enable_corruption = False
    material = env_cfg.scene.terrain.physics_material  # shared with the compliant tiles
    material.static_friction = material.dynamic_friction = SIM2SIM_FRICTION
    material.friction_combine_mode = "max"
    env_cfg.sim.physics_material = material
    events = env_cfg.events
    events.physics_material.params["static_friction_range"] = (SIM2SIM_FRICTION, SIM2SIM_FRICTION)
    events.physics_material.params["dynamic_friction_range"] = (SIM2SIM_FRICTION, SIM2SIM_FRICTION)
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

    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        terrain = cast(MixedTerrainImporter, base.scene.terrain)
        robot = base.scene["robot"]
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device)

        tile = torch.arange(base.num_envs, device=base.device) // len(SIM2SIM_COMMANDS)
        rows, cols = tile // gen.num_cols, tile % gen.num_cols
        assert terrain.terrain_origins is not None
        terrain.terrain_levels[:], terrain.terrain_types[:] = rows, cols
        terrain.env_origins[:] = terrain.terrain_origins[rows, cols]
        commands = torch.tensor(SIM2SIM_COMMANDS, device=base.device).repeat(num_tiles, 1)
        base.reset(seed=seed)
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
            for step in range(1, round(SIM2SIM_DURATION_S / base.step_dt) + 1):
                obs, _, dones, extras = env.step(policy(obs))
                terminated = dones.bool() & ~extras["time_outs"]
                fall_time[alive & terminated] = step * base.step_dt
                alive &= ~terminated
                data = robot.data
                lin_err += alive * (data.root_lin_vel_b.torch[:, :2] - commands[:, :2]).norm(dim=1)
                yaw_err += alive * (data.root_ang_vel_b.torch[:, 2] - commands[:, 2]).abs()
                steps += alive
        compliant = {(r, c): k for r, c, k in terrain.compliant_tiles}
        env.close()

    names = column_sub_terrains(gen)
    records = [
        {
            "row": r,
            "col": c,
            "terrain": names[c],
            "stiffness": compliant.get((r, c)),
            "command": list(SIM2SIM_COMMANDS[n % len(SIM2SIM_COMMANDS)]),
            "fell": not math.isnan(t),
            "fall_time_s": None if math.isnan(t) else t,
            "lin_vel_err": e / max(s, 1.0),
            "yaw_rate_err": y / max(s, 1.0),
        }
        for n, (r, c, t, e, y, s) in enumerate(
            zip(
                rows.tolist(), cols.tolist(), fall_time.tolist(), lin_err.tolist(), yaw_err.tolist(),
                steps.tolist(), strict=True,
            )
        )
    ]  # fmt: skip
    result: dict[str, object] = {
        "physics": physics,
        "checkpoint": str(checkpoint.resolve()),
        "protocol": {
            "task": task,
            "commands": SIM2SIM_COMMANDS,
            "duration_s": SIM2SIM_DURATION_S,
            "friction": SIM2SIM_FRICTION,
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


def _sim2sim_group(record: dict[str, object]) -> str:
    k = record["stiffness"]
    if k is None:
        return str(record["terrain"])
    return f"compliant k={k:.0e}" if cast(float, k) > 0 else "compliant rigid"


def _print_sim2sim(a: dict[str, object], b: dict[str, object]) -> None:
    """Fall rate and mean tracking errors (over robots that did not fall) per group, `a` / `b`."""
    groups: dict[str, tuple[list[dict[str, object]], list[dict[str, object]]]] = defaultdict(
        lambda: ([], [])
    )
    for side, result in enumerate((a, b)):
        for r in cast(list[dict[str, object]], result["records"]):
            groups[_sim2sim_group(r)][side].append(r)
            groups["all"][side].append(r)

    def stats(records: list[dict[str, object]]) -> tuple[float, float, float]:
        upright = [r for r in records if not r["fell"]]
        lin = sum(cast(float, r["lin_vel_err"]) for r in upright) / max(len(upright), 1)
        yaw = sum(cast(float, r["yaw_rate_err"]) for r in upright) / max(len(upright), 1)
        return 1.0 - len(upright) / len(records), lin, yaw

    lines = [
        f"{a['physics']}/{b['physics']}; tracking errors over robots that did not fall",
        f"{'group':>24} {'n':>4}   {'fell':>11}   {'lin err m/s':>11}   {'yaw err rad/s':>13}",
    ]
    for name, (p, q) in sorted(groups.items(), key=lambda item: (item[0] == "all", item[0])):
        if not p or not q:
            continue
        cells = [f"{x:5.2f}/{y:<5.2f}" for x, y in zip(stats(p), stats(q), strict=True)]
        lines.append(f"{name:>24} {len(p):>4}   {cells[0]:>11}   {cells[1]:>11}   {cells[2]:>13}")
    print("\n".join(lines))  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
