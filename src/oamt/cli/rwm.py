"""RWM-U offline: record a dataset with a policy in simulation, then train a policy on it without a simulator.

Upstream: robotic_world_model `scripts/train_offline.py` (1a603a1); upstream ships its datasets and has no recorder.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Protocol, cast

import cyclopts
import numpy as np
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils.seed import configure_seed  # noqa: E402
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner  # noqa: E402
from isaaclab_rl.entrypoints.common import dump_train_configs  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from rsl_rl.env import VecEnv  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli._rsl_rl import check_overrides  # noqa: E402
from oamt.rwm.algorithms.mbpo_ppo import MBPOPPO  # noqa: E402
from oamt.rwm.cfg import RslRlMbpoPpoRunnerCfg  # noqa: E402
from oamt.rwm.env.dataset_env import DatasetEnv  # noqa: E402

app = cyclopts.App(help=__doc__)


class _Dataset(Protocol):
    """The dataset fields every `*OfflineRunnerCfg` adds."""

    dataset_path: str
    num_dataset_envs: int


@torch.inference_mode()
def _rollout(
    env: VecEnv, policy: Callable[[TensorDict], torch.Tensor], num_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of (state, action that led to it, labels observed with it), and whether each ends an episode.

    Shapes (num_envs, num_steps, columns) and (num_envs, num_steps).
    """
    obs = env.get_observations()
    rows, ends = [], []
    for _ in range(num_steps):
        actions = policy(obs)
        obs, _, dones, extras = env.step(actions)
        seen = obs.select("state", "labels")
        done = dones.bool()  # the wrapper's dones are long
        # Isaac Lab fills final_obs only on steps with a reset: an episode's last row is the state before it
        if done.any():
            final = extras["final_obs"]
            for group in ("state", "labels"):
                seen[group] = torch.where(done[:, None], final[group], seen[group])
        rows.append(torch.cat((seen["state"], actions, seen["labels"]), dim=-1))
        ends.append(done)
    return torch.stack(rows, dim=1), torch.stack(ends, dim=1)


def split_episodes(rows: np.ndarray, ends: np.ndarray) -> list[np.ndarray]:
    """Return contiguous finite spans, breaking at episode ends and invalid rows."""
    if not len(rows):
        return []
    finite = np.isfinite(rows).all(axis=1)
    starts = finite & np.r_[True, (ends | ~finite)[:-1]]
    stops = finite & np.r_[(~finite)[1:], True]
    stops |= finite & ends
    return [
        rows[start : stop + 1]
        for start, stop in zip(np.flatnonzero(starts), np.flatnonzero(stops), strict=True)
    ]


@app.command
def record(
    task: str,
    checkpoint: Path,
    output: Path,
    *,
    num_envs: int = 1,
    num_steps: int = 10000,
    seed: int = 42,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Record a policy's transitions as an offline dataset, one CSV per finite span (upstream's columns).

    Episodes are given a time limit beyond the recording, but a task may end them sooner (the arena's, at its own
    time limit or when the robot leaves it). A file contains a contiguous span of finite rows from one episode.
    Finite falls keep their termination label. `DatasetEnv` ends an episode at the end of every file.

    Args:
        task: A `-WorldModel` task, whose env has the state and label groups.
        checkpoint: Policy checkpoint (`model_N.pt`).
        output: Directory for `state_action_data_<env>_<span>.csv`; it must hold no CSV yet.
        num_envs: Robots recorded in parallel.
        num_steps: Control steps per robot.
        seed: Environment and torch seed.
        device: Simulation and policy device.
        overrides: Extra `key=value` config overrides; repeat the flag.
    """
    if any(output.glob("*.csv")):
        raise ValueError(f"{output} already holds a recording")
    # Explicit overrides: with None the resolver parses sys.argv, which holds cyclopts options.
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=overrides)
    check_overrides(env_cfg, agent_cfg, overrides)
    agent_cfg = cast(RslRlMbpoPpoRunnerCfg, agent_cfg)
    agent_cfg.device = device
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    env_cfg.sim.device = device
    env_cfg.episode_length_s = 2 * num_steps * env_cfg.sim.dt * env_cfg.decimation
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        # the policy only: the checkpoint's world model may have another ensemble size than the task's
        runner.load(str(checkpoint), {"actor": True, "world_model": False}, map_location=device)
        torch.manual_seed(seed)
        env.reset()
        data, ends = _rollout(env, runner.get_inference_policy(device), num_steps)
        data, ends = data.cpu().numpy(), ends.cpu().numpy()
        env.close()
    output.mkdir(parents=True, exist_ok=True)
    spans = 0
    for index, (rows, env_ends) in enumerate(zip(data, ends, strict=True)):
        for span, part in enumerate(split_episodes(rows, env_ends)):
            name = f"state_action_data_{index}_{span:04d}.csv"
            np.savetxt(output / name, part, fmt="%.6g", delimiter=",")
            spans += 1
    terminal = data[..., -1]
    falls = int(np.count_nonzero(np.isfinite(terminal) & (terminal > 0.5)))
    print(f"{data.shape[0]} x {num_steps} steps, {spans} files, {falls} falls -> {output}")  # noqa: T201  # CLI report


@app.command
def forecast(
    task: str,
    dataset: Path,
    world_model: Path,
    *,
    horizons: tuple[int, ...] = (1, 50, 400),
    num_envs: int = 64,
    num_trajectories: int = 1000,
    seed: int = 42,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Relative error of a world model's autoregressive forecasts along a dataset's recorded actions.

    Each forecast is conditioned on the recorded history before its start, then rolls the model's mean prediction
    forward under the recorded actions, as the learner's own evaluation does: the summed absolute error of the
    normalized states over the summed absolute normalized targets.

    Args:
        task: A `-WorldModel` task whose runner config builds the world model of the checkpoint.
        dataset: CSV file or directory of CSV files (`oamt-rwm record`).
        world_model: Checkpoint with a world model.
        horizons: Forecast lengths [control steps]; a dataset needs episodes of 31 steps more than the longest.
        num_envs: Dataset segments replayed in parallel to fill replay.
        num_trajectories: Forecasts per horizon.
        seed: Torch seed of the sampled forecasts.
        device: Evaluation device.
        overrides: Extra `key=value` config overrides; repeat the flag.
    """
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=overrides)
    check_overrides(env_cfg, agent_cfg, overrides)
    agent_cfg = cast(
        RslRlMbpoPpoRunnerCfg, handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    )
    agent_cfg.device = device
    # replay stores the recorded actions; nothing is fitted or imagined
    agent_cfg.obs_groups["prev_action"] = ["prev_action"]
    algorithm = agent_cfg.algorithm
    algorithm.world_model_cfg.load_path = str(world_model.resolve())
    algorithm.use_real_rollouts = False
    algorithm.num_imagined_envs = 1  # MBPOPPO refuses to train on nothing; nothing is trained here
    env = DatasetEnv(env_cfg, agent_cfg, str(dataset.resolve()), num_envs, device)
    algorithm.world_model_cfg.replay_buffer_capacity = num_envs * (int(env.max_episode_length) + 1)
    alg = cast(MBPOPPO, create_rsl_rl_runner(env, agent_cfg).alg)
    torch.manual_seed(seed)
    with torch.inference_mode():
        obs = env.get_observations().to(device)
        for _ in range(env.max_episode_length):
            alg.act(obs)
            obs, rewards, dones, extras = env.step(torch.zeros(num_envs, env.num_actions))
            alg.process_env_step(obs, rewards, dones, extras)
    dynamics = alg.dynamics
    dynamics.num_eval_trajectories = num_trajectories
    for horizon in horizons:
        dynamics.eval_trajectory_length = horizon
        result = dynamics.evaluate()
        if not result:
            raise ValueError(
                f"no episode covers a {horizon}-step forecast and its history within one of the "
                f"{num_envs} dataset segments; try fewer `--num-envs`"
            )
        error = float(result["autoregressive_error"])
        print(f"forecast {horizon:4d} steps: relative error {error:.4f}")  # noqa: T201  # CLI report


@app.command
def offline(
    task: str,
    dataset: Path,
    world_model: Path,
    *,
    checkpoint: Path | None = None,
    max_iterations: int | None = None,
    seed: int | None = None,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Train a policy on imagined rollouts from a dataset, with a fixed world model ensemble and no simulator.

    Args:
        task: An `-Imagination` task; its `rsl_rl_offline_cfg_entry_point` is the runner config.
        dataset: CSV file or directory of CSV files (`oamt-rwm record`).
        world_model: Checkpoint with a five-member world model, e.g. phase 1 with `ensemble_size=5`.
        checkpoint: Checkpoint to continue, loaded as in phase 2 (`agent.algorithm.load_policy=true` for its policy).
        max_iterations: Learner iterations; the config's by default.
        seed: Torch seed; the config's by default.
        device: Training device.
        overrides: Extra `key=value` config overrides; repeat the flag.
    """
    env_cfg, agent_cfg = resolve_task_config(
        task, "rsl_rl_offline_cfg_entry_point", overrides=overrides
    )
    check_overrides(env_cfg, agent_cfg, overrides)
    agent_cfg = cast(RslRlMbpoPpoRunnerCfg, agent_cfg)
    data_cfg = cast(_Dataset, agent_cfg)
    data_cfg.dataset_path = str(dataset.resolve())
    agent_cfg.algorithm.world_model_cfg.load_path = str(world_model.resolve())
    agent_cfg.device = device
    if max_iterations is not None:
        agent_cfg.max_iterations = max_iterations
    if seed is not None:
        agent_cfg.seed = seed
    configure_seed(agent_cfg.seed)

    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{agent_cfg.run_name}"
    log_dir = str(Path("logs", "rsl_rl", agent_cfg.experiment_name, run_name).resolve())
    env = DatasetEnv(env_cfg, agent_cfg, data_cfg.dataset_path, data_cfg.num_dataset_envs, device)
    runner = create_rsl_rl_runner(env, agent_cfg, log_dir=log_dir)
    runner.add_git_repo_to_log(__file__)
    if checkpoint is not None:
        load_cfg = {**runner.alg.get_default_load_cfg(), "optimizer": False}
        runner.load(str(checkpoint), load_cfg=load_cfg, map_location=device)
    dump_train_configs(log_dir, env_cfg, agent_cfg)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
