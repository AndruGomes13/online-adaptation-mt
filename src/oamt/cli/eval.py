"""Headless evaluation of locomotion policies in any registered task, over each env's first episodes.

Return, falls, episode length, tracking errors and episode means, and one record per episode with the fields every
env shares (`shared_records`). Envs that report their episodes add their own fields to the records, and their own
summary of them with a 95% bootstrap interval. Policies are checkpoints, loaded as the actor their run built, or
TorchScript exports (`export`, for RMA). Strip crossings per speed are `oamt-strip`.
"""

import json
import math
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import cast

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.io import load_yaml  # noqa: E402
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from rsl_rl.models import MLPModel  # noqa: E402
from rsl_rl.utils import resolve_class  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli._rsl_rl import check_overrides, git_commit  # noqa: E402
from oamt.effort import FootSlip, joint_power  # noqa: E402
from oamt.stats import bootstrap_interval  # noqa: E402

REWARD = "Episode_Reward/"
GRAVITY = 9.81
# the termination that means success: the first of these the env has
SUCCESS_TERMS = ("crossed", "done", "time_out")
app = cyclopts.App(help=__doc__)


class EpisodeMeans:
    """Means over the finished episodes of an env's `extras["log"]`, whose entries are means over a step's resets.

    Skipped: entries about every env (`Episode_Termination/`, `Curriculum/`), non-scalars, and NaNs (undefined for
    every reset).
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


class ExportedPolicy:
    """A TorchScript export called on the observation groups its `input_names` lists (`obs` is the `policy` group)."""

    def __init__(self, module: torch.jit.ScriptModule) -> None:
        self.module = module
        self.groups = ["policy" if name == "obs" else name for name in module.input_names]

    def __call__(self, obs: TensorDict) -> torch.Tensor:
        return self.module(*(obs[group] for group in self.groups))

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass


Policy = MLPModel | ExportedPolicy


def shared_records(
    ended_by: dict[str, list[bool]],
    fell: list[bool],
    metrics: Mapping[str, Sequence[float | None]],
) -> list[dict[str, object]]:
    """The fields every env's episode records share, one record per ended episode.

    `outcome` is the termination term that ended the episode (`ended_by`: per term, whether it fired). Of several in
    one step the first counts, in the envs' own order: diverged, fell, another failure, the success, out of time.
    """
    success = next((term for term in SUCCESS_TERMS if term in ended_by), None)
    others = [t for t in ended_by if t not in ("diverged", "fell", success, "time_out")]
    terms = [t for t in ("diverged", "fell", *others, success, "time_out") if t in ended_by]
    records: list[dict[str, object]] = []
    for i, fallen in enumerate(fell):
        outcome = next((term for term in terms if ended_by[term][i]), None)
        records.append(
            {
                "outcome": outcome,
                "success": outcome == success,
                "fell": fallen,
                **{name: values[i] for name, values in metrics.items()},
            }
        )
    return records


@torch.inference_mode()
def rollout(
    env: RslRlVecEnvWrapper, policies: list[Policy], episodes_per_env: int
) -> list[dict[str, object]]:
    """Roll out until every env has finished `episodes_per_env` episodes; only those count.

    Policy k acts on envs [k n, (k + 1) n), n = num_envs / len(policies); its results and records (env indices from
    its block's start) are that block's. An episode's tracking errors are means over its finite samples, and the
    summary's are means over episodes. A fall is the env's `fell` term or, in an env without one, any termination that
    is not a time-out; a diverged episode is not a fall.
    """
    base = cast(ManagerBasedRLEnv, env.unwrapped)
    robot = base.scene["robot"]
    weight = robot.data.body_mass.torch.sum(dim=1).to(base.device) * GRAVITY
    measures_slip = "contact_forces" in base.scene.sensors and hasattr(base.cfg, "foot")
    foot_slip = FootSlip(base) if measures_slip else None
    num_envs = base.num_envs
    n = num_envs // len(policies)
    logs: dict[int, dict[str, object]] = {}  # this step's `extras["log"]` per block
    reset_idx = base._reset_idx  # noqa: SLF001

    def reset_by_block(env_ids: torch.Tensor) -> None:  # step() passes tensors only
        for k in (env_ids // n).unique().tolist():
            reset_idx(env_ids[env_ids // n == k])
            logs[k] = base.extras["log"]

    obs = env.get_observations()
    # per env, over its episode so far; distance along the commanded directions
    totals = ("return", "length", "distance", "energy", "slip")
    ep = {name: torch.zeros(num_envs, device=base.device) for name in totals}
    # the planar and yaw tracking errors, and the finite samples of each
    ep |= {name: torch.zeros(num_envs, 2, device=base.device) for name in ("error", "samples")}
    # env index, return, length and tracking errors of each counted episode
    ended: list[torch.Tensor] = []
    termination = base.termination_manager
    terms = termination.active_terms
    # per env, over counted episodes; terms firing together each count, so the shares may sum past 1
    falls = torch.zeros(num_envs, device=base.device)
    terminations = torch.zeros_like(falls)
    divergences = torch.zeros_like(falls)
    ended_by = torch.zeros(len(terms), num_envs, device=base.device)
    episodes = [EpisodeMeans() for _ in policies]
    # one record per counted episode: the shared fields and the env's own
    records: list[list[dict[str, object]]] = [[] for _ in policies]
    reported: list[list[dict[str, object]]] = [[] for _ in policies]  # those the env reported too
    finished = torch.zeros(num_envs, dtype=torch.long, device=base.device)
    # Isaac Lab logs one mean over a step's resets; resetting block by block gives one per block
    base._reset_idx = reset_by_block  # ty: ignore[invalid-assignment]  # noqa: SLF001
    while (finished < episodes_per_env).any():
        command = base.command_manager.get_command("base_velocity")
        lin = torch.norm(command[:, :2] - robot.data.root_lin_vel_b.torch[:, :2], dim=1)
        ang = torch.abs(command[:, 2] - robot.data.root_ang_vel_b.torch[:, 2])
        errors = torch.stack((lin, ang), dim=1)
        finite = errors.isfinite()
        ep["error"] += torch.where(finite, errors, 0.0)
        ep["samples"] += finite
        direction = torch.nn.functional.normalize(command[:, :2], dim=1)
        along = (robot.data.root_lin_vel_b.torch[:, :2] * direction).sum(dim=1)
        ep["distance"] += along * base.step_dt
        ep["energy"] += joint_power(robot) * base.step_dt
        if foot_slip is not None:
            ep["slip"] += foot_slip() * base.step_dt
        logs.clear()
        actions = [policy(obs[k * n : (k + 1) * n]) for k, policy in enumerate(policies)]
        obs, rewards, dones, extras = env.step(torch.cat(actions))
        for k, policy in enumerate(policies):
            policy.reset(dones[k * n : (k + 1) * n])
        ep["return"] += rewards
        ep["length"] += 1
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) == 0:
            continue
        ids = done_ids[finished[done_ids] < episodes_per_env]
        finished[done_ids] += 1
        terminated = termination.terminated[ids]
        diverged = (
            termination.get_term("diverged")[ids]
            if "diverged" in terms
            else torch.zeros_like(terminated)
        )
        fell = (termination.get_term("fell")[ids] if "fell" in terms else terminated) & ~diverged
        terminations[ids] += terminated.float()
        divergences[ids] += diverged.float()
        falls[ids] += fell.float()
        for t, term in enumerate(terms):
            ended_by[t, ids] += termination.get_term(term)[ids].float()
        length = ep["length"][ids]
        tracking = ep["error"][ids] / ep["samples"][ids]  # NaN without a finite sample
        ended.append(
            torch.cat(
                (torch.stack([ids.float(), ep["return"][ids], length], dim=1), tracking), dim=1
            )
        )
        shared = shared_records(
            {term: termination.get_term(term)[ids].tolist() for term in terms},
            fell.tolist(),
            {
                "time_s": (length * base.step_dt).tolist(),
                "return": ep["return"][ids].tolist(),
                "lin_vel_error_mps": tracking[:, 0].tolist(),
                "yaw_rate_error_radps": tracking[:, 1].tolist(),
                "distance_m": ep["distance"][ids].tolist(),
                "energy_per_weight_m": (ep["energy"][ids] / weight[ids]).tolist(),
                "foot_slip_m": (  # without a contact sensor, unmeasured
                    ep["slip"][ids].tolist() if foot_slip is not None else [None] * len(ids)
                ),
            },
        )
        for total in ep.values():
            total[done_ids] = 0.0
        for k, log in logs.items():
            if counted := int((ids // n == k).sum().item()):
                # the log averages over all of the block's resets this step: its few uncounted ones are in it too
                episodes[k].add(log, counted)
        own = {record["env"]: record for record in extras.get("episodes", [])}
        for i, record in zip(ids.tolist(), shared, strict=True):
            # an env that measures a shared field itself keeps its own value
            records[i // n].append(record | own.get(i, {}) | {"env": i % n})
            if i in own:
                reported[i // n].append(records[i // n][-1])
    del base._reset_idx  # noqa: SLF001
    table = torch.cat(ended).cpu()
    episode_log = getattr(base, "episode_log", None)
    results: list[dict[str, object]] = []
    for k, (mine, theirs) in enumerate(zip(records, reported, strict=True)):
        s = slice(k * n, (k + 1) * n)
        block = table[table[:, 0] // n == k]
        returns, lengths = block[:, 1], block[:, 2]
        count = len(block)
        summarized = bool(theirs) and episode_log is not None
        # an env that reports its episodes has its entries taken from those
        means = episodes[k].means() | (episode_log(theirs) if summarized else {})
        lin_error, yaw_error = block[:, 3:].nanmean(dim=0).tolist()
        results.append(
            {
                "num_episodes": count,
                "mean_return": returns.mean().item(),
                "std_return": returns.std().item() if count > 1 else 0.0,
                "mean_episode_length_s": lengths.mean().item() * base.step_dt,
                "fall_rate": falls[s].sum().item() / count,
                "termination_rate": terminations[s].sum().item() / count,
                "divergence_rate": divergences[s].sum().item() / count,
                "lin_vel_xy_tracking_error_mps": lin_error,
                "ang_vel_z_tracking_error_radps": yaw_error,
                "episode_reward_terms": {
                    key.removeprefix(REWARD): v
                    for key, v in means.items()
                    if key.startswith(REWARD)
                },
                "episode_metrics": {
                    key: v for key, v in means.items() if not key.startswith(REWARD)
                }
                | {
                    f"Termination/{term}": ends / count
                    for term, ends in zip(terms, ended_by[:, s].sum(1).tolist(), strict=True)
                },
                "episode_metrics_ci": (
                    bootstrap_interval(episode_log, [theirs]) if summarized else {}
                ),
                "episodes": mine,
            }
        )
    return results


def load_policy(env: RslRlVecEnvWrapper, path: str, device: str) -> Policy:
    """A TorchScript export as it is, or a checkpoint's actor as its run's `params/agent.yaml` builds it."""
    with zipfile.ZipFile(path) as archive:
        exported = any(name.endswith("/constants.pkl") for name in archive.namelist())
    if exported:  # TorchScript archives hold a `constants.pkl`, `torch.save` checkpoints do not
        return ExportedPolicy(torch.jit.load(path, map_location=device))
    cfg = load_yaml(str(Path(path).parent / "params" / "agent.yaml"))
    actor_class, actor_cfg = resolve_class(cfg["actor"])
    obs = env.get_observations()
    actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **actor_cfg)
    actor.load_state_dict(
        torch.load(path, map_location=device, weights_only=False)["actor_state_dict"]
    )
    return actor.to(device).eval()


def task_cfgs(
    task: str, physics: str | None, device: str, overrides: tuple[str, ...]
) -> tuple[ManagerBasedRLEnvCfg, RslRlOnPolicyRunnerCfg]:
    """The task's env and runner configs with the physics preset, overrides and device applied."""
    # Explicit overrides: with None the resolver parses sys.argv, which holds cyclopts options.
    env_cfg, agent_cfg = resolve_task_config(
        task,
        "rsl_rl_cfg_entry_point",
        overrides=[*([f"physics={physics}"] if physics is not None else []), *overrides],
    )
    check_overrides(env_cfg, agent_cfg, overrides)
    agent_cfg = cast(RslRlOnPolicyRunnerCfg, agent_cfg)
    env_cfg.sim.device = device
    agent_cfg.device = device  # the runner is built on this; keep it with the env
    return env_cfg, agent_cfg


@app.default
def main(
    task: str,
    policies: list[str],
    *,
    num_envs: int | None = None,
    episodes_per_env: int = 2,
    batch: bool = False,
    seed: int = 42,
    physics: str | None = None,
    device: str = "cuda:0",
    output: Path | None = None,
    overrides: tuple[str, ...] = (),
) -> None:
    """Evaluate checkpoints in one task with the same seed.

    Args:
        task: Gym task id whose environment (terrain, rewards, randomization) is used.
        policies: `label=path`, one per policy: a training checkpoint (`model_N.pt`, its actor built from the run's
            `params/agent.yaml`) or a TorchScript export (`oamt-eval export`).
        num_envs: Parallel environments per policy; the task's own by default.
        episodes_per_env: Episodes counted per environment, its first ones.
        batch: Roll out all policies at once, each on its own num_envs envs; only for tasks whose per-env setup
            repeats every num_envs envs (the rough tiles at 800, the blocks at 128, a strip with envs a multiple of
            its speeds, the course). Unlike a sequential run, the policies then see different random draws.
        seed: Environment and torch seed.
        physics: Backend preset name, e.g. `ovphysx` or `newton_mjwarp`; the task's own by default.
        device: Simulation and policy device.
        output: JSON file for the results.
        overrides: Extra `key=value` config overrides; repeat the flag.
    """
    commit = git_commit() if output is not None else None
    env_cfg, agent_cfg = task_cfgs(task, physics, device, overrides)
    if num_envs is not None:
        env_cfg.scene.num_envs = num_envs
    per_policy = env_cfg.scene.num_envs
    if batch:
        env_cfg.scene.num_envs = per_policy * len(policies)
    env_cfg.seed = seed
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        labels, paths = zip(*(entry.split("=", 1) for entry in policies), strict=True)
        loaded = [load_policy(env, path, device) for path in paths]
        outcomes: list[dict[str, object]] = []
        for group in [loaded] if batch else [[policy] for policy in loaded]:
            torch.manual_seed(seed)
            env.reset()
            outcomes += rollout(env, group, episodes_per_env)
        results = {
            label: {"checkpoint": str(Path(path).resolve()), **result}
            for label, path, result in zip(labels, paths, outcomes, strict=True)
        }
        # what ran: the env may swap the solver (sand), and `physics` is None for the task's own
        backend = type(env.unwrapped.cfg.sim.physics).__name__
        env.close()

    header = (
        f"{'policy':<16}{'return':>10}{'terminated':>12}{'fell':>9}{'diverged':>10}"
        f"{'ep len [s]':>12}{'v_xy err':>10}{'w_z err':>10}"
    )
    lines = [header, "-" * len(header)]
    for label, r in results.items():
        lines.append(
            f"{label:<16}{r['mean_return']:>10.2f}{r['termination_rate']:>12.3f}{r['fall_rate']:>9.3f}"
            f"{r['divergence_rate']:>10.3f}{r['mean_episode_length_s']:>12.2f}"
            f"{r['lin_vel_xy_tracking_error_mps']:>10.3f}{r['ang_vel_z_tracking_error_radps']:>10.3f}"
        )
    lines.append("")
    for label, r in results.items():
        metrics = cast("dict[str, float]", r["episode_metrics"])
        cis = cast("dict[str, tuple[float, float]]", r["episode_metrics_ci"])
        lines.extend(
            f"{label:<16}{value:>10.3f}  {key}"
            + (f"  [{cis[key][0]:.3f}, {cis[key][1]:.3f}]" if key in cis else "")
            for key, value in metrics.items()
        )
    print("\n".join(lines))  # noqa: T201  # CLI report
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "task": task,
                    "num_envs": per_policy,
                    "episodes_per_env": episodes_per_env,
                    "batch": batch,
                    "seed": seed,
                    "physics": physics,
                    "backend": backend,
                    "versions": {name: version(name) for name in ("isaaclab", "newton")},
                    "overrides": list(overrides),
                    "commit": commit,
                    "results": results,
                },
                indent=2,
            )
        )


@app.command
def export(
    checkpoint: Path,
    *,
    physics: str | None = None,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Write `checkpoint`'s policy as TorchScript to `<run>/exported/<checkpoint name>`, built by its run's task.

    Args:
        checkpoint: Training checkpoint (`model_N.pt`).
        physics: Backend preset name; the task's own by default.
        device: Simulation device.
        overrides: Extra `key=value` config overrides; repeat the flag.
    """
    task = json.loads((checkpoint.parent / "run.json").read_text())["task"]
    env_cfg, agent_cfg = task_cfgs(task, physics, device, overrides)
    env_cfg.scene.num_envs = 1
    out = checkpoint.parent / "exported" / checkpoint.name
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)))
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(str(checkpoint), map_location=device)
        runner.export_policy_to_jit(str(out.parent), out.name)
        env.close()
    print(out)  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
