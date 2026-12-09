"""Headless evaluation of locomotion policies: return, falls, episode length, tracking errors, episode means.

The default command rolls out any registered task. Envs that report their episodes (strip crossings, the Mixed
tiles, the course) add their own summary of them, with a 95% bootstrap interval, and are saved with the results.
`export` writes a policy as TorchScript, for policies whose
runner cannot be built on the eval envs (RMA). Strip crossings per speed are `oamt-strip`.
"""

import json
import math
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import cast

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils import to_dict  # noqa: E402
from isaaclab.utils.io import load_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from rsl_rl.models import MLPModel  # noqa: E402
from rsl_rl.utils import resolve_class, resolve_obs_groups  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli._rsl_rl import check_overrides, create_rsl_rl_runner  # noqa: E402
from oamt.stats import bootstrap_interval  # noqa: E402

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


class ExportedPolicy:
    """A TorchScript policy (`oamt-eval export`), fed the observation groups its inputs name; "obs" is `policy`."""

    def __init__(self, module: torch.jit.ScriptModule) -> None:
        self.module = module.eval()
        names: list[str] = getattr(module, "input_names", ["obs"])
        self.groups = ["policy" if name == "obs" else name for name in names]

    def __call__(self, obs: TensorDict) -> torch.Tensor:
        return self.module(*(obs[group] for group in self.groups))

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass


Policy = MLPModel | ExportedPolicy


@torch.inference_mode()
def rollout(
    env: RslRlVecEnvWrapper, policies: list[Policy], episodes_per_env: int
) -> list[dict[str, object]]:
    """Each env's first `episodes_per_env` episodes; an env that finishes early starts more, which do not count.

    Policy k acts on its block of envs, `[k n, (k + 1) n)` for n = num_envs / len(policies), and gets that block's
    results, its records' env indices counted within the block. The env resets each block apart, so that its log
    is per block too; the blocks are alike only if the task's per-env setup repeats every n envs.
    """
    base = cast(ManagerBasedRLEnv, env.unwrapped)
    num_steps = int(base.max_episode_length) * episodes_per_env  # no episode is longer
    robot = base.scene["robot"]
    num_envs, blocks = base.num_envs, len(policies)
    if num_envs % blocks:
        raise ValueError(f"{num_envs} envs do not split into {blocks} equal blocks")
    n = num_envs // blocks
    logs: dict[int, dict[str, object]] = {}  # this step's `extras["log"]` per block
    reset_idx = base._reset_idx  # noqa: SLF001  # wrapped until the rollout ends: Isaac Lab logs no blocks

    def reset_by_block(env_ids: torch.Tensor | slice) -> None:
        dtype = (
            env_ids.dtype if isinstance(env_ids, torch.Tensor) else torch.long
        )  # step() passes int32
        ids = torch.arange(num_envs, dtype=dtype, device=base.device)[env_ids]
        for k in (ids // n).unique().tolist():
            reset_idx(ids[ids // n == k])
            logs[k] = base.extras["log"]

    for policy in policies:
        policy.reset()  # a recurrent policy forgets earlier rollouts
    obs = env.get_observations()
    ep_return = torch.zeros(num_envs, device=base.device)
    ep_length = torch.zeros(num_envs, device=base.device)
    ended: list[torch.Tensor] = []  # env index, return and length of each counted episode
    terms = base.termination_manager.active_terms
    # per env: counted episodes that fell, and that each term ended (terms firing together each count, so the
    # shares may sum past 1)
    falls = torch.zeros(num_envs, device=base.device)
    ended_by = torch.zeros(len(terms), num_envs, device=base.device)
    lin_err = torch.zeros(num_envs, dtype=torch.float64, device=base.device)
    ang_err = torch.zeros(num_envs, dtype=torch.float64, device=base.device)
    samples = torch.zeros(num_envs, device=base.device)
    episodes = [EpisodeMeans() for _ in policies]
    # one record per finished episode, from envs that report them (strip crossings, Mixed tiles, the course)
    records: list[list[dict[str, object]]] = [[] for _ in policies]
    finished = torch.zeros(num_envs, dtype=torch.long, device=base.device)
    base._reset_idx = reset_by_block  # noqa: SLF001
    try:
        for _ in range(num_steps):
            live = finished < episodes_per_env  # in a counted episode
            command = base.command_manager.get_command("base_velocity")
            lin_err += live * torch.norm(
                command[:, :2] - robot.data.root_lin_vel_b.torch[:, :2], dim=1
            )
            ang_err += live * torch.abs(command[:, 2] - robot.data.root_ang_vel_b.torch[:, 2])
            samples += live
            logs.clear()
            actions = [policy(obs[k * n : (k + 1) * n]) for k, policy in enumerate(policies)]
            obs, rewards, dones, extras = env.step(torch.cat(actions))
            for k, policy in enumerate(policies):
                policy.reset(dones[k * n : (k + 1) * n])
            ep_return += rewards
            ep_length += 1
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if len(done_ids) == 0:
                continue
            ids = done_ids[finished[done_ids] < episodes_per_env]
            finished[done_ids] += 1
            falls[ids] += (~extras["time_outs"][ids]).float()
            for t, term in enumerate(terms):
                ended_by[t, ids] += base.termination_manager.get_term(term)[ids].float()
            ended.append(torch.stack([ids.float(), ep_return[ids], ep_length[ids]], dim=1))
            ep_return[done_ids] = 0.0
            ep_length[done_ids] = 0.0
            counted = set(ids.tolist())
            for record in extras.get("episodes", []):
                if record["env"] in counted:
                    k = record["env"] // n
                    records[k].append(record | {"env": record["env"] - k * n})
            for k, log in logs.items():
                # the env's log averages over all of a block's resets this step: its means (Episode_Reward/*,
                # Metrics/*) skip the steps where a restarted episode also ended; the records take every counted one
                in_block = (done_ids // n == k).sum().item()
                counted_in_block = (ids // n == k).sum().item()
                if counted_in_block and counted_in_block == in_block:
                    episodes[k].add(log, int(counted_in_block))
            if (finished >= episodes_per_env).all():
                break
    finally:
        del base._reset_idx  # noqa: SLF001
    table = torch.cat(ended) if ended else torch.zeros(0, 3, device=base.device)
    episode_log = getattr(base, "episode_log", None)

    def per_block(per_env: torch.Tensor) -> torch.Tensor:  # the envs are laid out block after block
        return per_env.view(*per_env.shape[:-1], blocks, n).sum(-1).double().cpu()

    lin_errs, ang_errs, steps = per_block(lin_err), per_block(ang_err), per_block(samples)
    fall_counts, term_counts = per_block(falls), per_block(ended_by)
    results: list[dict[str, object]] = []
    for k in range(blocks):
        mine = table[(table[:, 0] // n) == k]
        returns, lengths = mine[:, 1].cpu(), mine[:, 2]
        count = max(len(mine), 1)
        reported = bool(records[k]) and episode_log is not None
        means = episodes[k].means() | (episode_log(records[k]) if reported else {})
        results.append(
            {
                "num_episodes": len(mine),
                "mean_return": returns.mean().item() if len(mine) else 0.0,
                "std_return": returns.std().item() if len(mine) > 1 else 0.0,
                "mean_episode_length_s": lengths.sum().item() / count * base.step_dt,
                "fall_rate": fall_counts[k].item() / count,
                "lin_vel_xy_tracking_error_mps": lin_errs[k].item() / max(steps[k].item(), 1.0),
                "ang_vel_z_tracking_error_radps": ang_errs[k].item() / max(steps[k].item(), 1.0),
                "episode_reward_terms": {
                    key.removeprefix(REWARD): v
                    for key, v in means.items()
                    if key.startswith(REWARD)
                },
                "episode_metrics": {
                    key: v for key, v in means.items() if not key.startswith(REWARD)
                }
                | {
                    f"Termination/{term}": term_counts[t, k].item() / count
                    for t, term in enumerate(terms)
                },
                "episode_metrics_ci": bootstrap_interval(episode_log, [records[k]])
                if reported
                else {},
                "episodes": records[k],
            }
        )
    return results


def _is_torchscript(path: str) -> bool:
    """TorchScript archives hold a `constants.pkl`; `torch.save` checkpoints do not."""
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(name.endswith("/constants.pkl") for name in archive.namelist())


def load_policy(
    env: RslRlVecEnvWrapper, agent_cfg: RslRlOnPolicyRunnerCfg, path: str, device: str
) -> Policy:
    """A TorchScript export as it is, or a checkpoint's actor as its run built it.

    The run's `params/agent.yaml` describes the actor; a checkpoint saved without one gets the eval task's.
    """
    if not _is_torchscript(path):
        saved = Path(path).parent / "params" / "agent.yaml"
        cfg = load_yaml(str(saved)) if saved.exists() else to_dict(agent_cfg)
        obs = env.get_observations()
        return load_actor(obs, env.num_actions, cfg["actor"], cfg["obs_groups"], path, device)
    policy = ExportedPolicy(torch.jit.load(path, map_location=device))
    if missing := set(policy.groups) - set(env.get_observations().keys()):
        raise ValueError(
            f"{path} reads the observation groups {sorted(missing)}, which the env lacks."
        )
    return policy


def load_actor(
    obs: TensorDict,
    num_actions: int,
    actor: dict[str, object],
    obs_groups: dict[str, list[str]],
    path: str,
    device: str,
) -> MLPModel:
    """The actor alone, so the eval envs need only the groups it reads (not the critic's or a world model's)."""
    actor_class, actor_cfg = resolve_class(actor)
    sets = {name: groups for name, groups in obs_groups.items() if name == "actor"}
    model = actor_class(
        obs, resolve_obs_groups(obs, sets, ["actor"]), "actor", num_actions, **actor_cfg
    )
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["actor_state_dict"])
    return model.to(device).eval()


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
    # Isaac Lab 3.0.0 writes rsl_rl 5 model configs; this rewrites them for the installed rsl_rl 6.
    agent_cfg = cast(
        RslRlOnPolicyRunnerCfg, handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    )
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
    """Evaluate checkpoints in one task with the same seed: one after the other, or with `--batch` in one rollout.

    Args:
        task: Gym task id whose environment (terrain, rewards, randomization) is used.
        policies: `label=path`, one per policy: a training checkpoint (`model_N.pt`), whose actor is built as its
            run's `params/agent.yaml` says (any rsl_rl model, recurrent ones too), or a TorchScript export
            (`oamt-eval export`) for actors that need groups the eval envs lack (RMA phase 1's env factors).
        num_envs: Parallel environments, per policy; the task's own by default.
        episodes_per_env: Episodes each environment contributes, its first; the run lasts as many full-length
            episodes.
        batch: Roll out every policy at once, each on its own `num_envs` envs, instead of one after the other; for
            tasks whose per-env setup repeats every `num_envs` envs (the Mixed tiles, a strip whose envs are a
            multiple of its speeds, the course). The policies then share no random draws.
        seed: Environment and torch seed.
        physics: Backend preset name, e.g. `ovphysx` or `newton_mjwarp`; the task's own by default.
        device: Simulation and policy device.
        output: JSON file for the results.
        overrides: Extra `key=value` config overrides; repeat the flag.
    """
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
        entries = [entry.split("=", 1) for entry in policies]
        pairs = [(entry, load_policy(env, agent_cfg, entry[1], device)) for entry in entries]
        results: dict[str, dict[str, object]] = {}
        for group in [pairs] if batch else [[pair] for pair in pairs]:
            torch.manual_seed(seed)
            env.reset()
            outcomes = rollout(env, [policy for _, policy in group], episodes_per_env)
            for ((label, path), _), result in zip(group, outcomes, strict=True):
                results[label] = {"checkpoint": str(Path(path).resolve()), **result}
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
                    "overrides": list(overrides),
                    "commit": _commit(),
                    "results": results,
                },
                indent=2,
            )
        )


def _commit() -> str:
    """The checkout's commit, `-dirty` if it has changes."""
    cmd = ["git", "describe", "--always", "--dirty"]
    return subprocess.run(
        cmd, cwd=Path(__file__).parent, capture_output=True, text=True
    ).stdout.strip()


@app.command
def export(
    task: str,
    checkpoint: Path,
    *,
    physics: str | None = None,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Export `checkpoint`'s policy as TorchScript, `<run>/exported/<checkpoint name>`, through `task`'s runner.

    The export reads only the observation groups the policy acts on (RMA phase 2: `policy` and `history`).

    Args:
        task: The checkpoint's training task, whose runner loads it.
        checkpoint: Training checkpoint (`model_N.pt`).
        physics: Backend preset name; the task's own by default.
        device: Simulation device.
        overrides: Extra `key=value` config overrides; repeat the flag.
    """
    env_cfg, agent_cfg = task_cfgs(task, physics, device, overrides)
    env_cfg.scene.num_envs = 1
    out = checkpoint.parent / "exported" / checkpoint.name
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)))
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(checkpoint), map_location=device)
        runner.export_policy_to_jit(str(out.parent), out.name)
        env.close()
    print(out)  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
