"""Frozen policies on the arena evaluations of the loop: does a better controller get the loop's gains for free?

    python experiments/isaac_lotf/frozen.py score ice out.json start=<model_1499.pt> rma=<exported/model_999.pt>
    python experiments/isaac_lotf/frozen.py check <exported/model_999.pt>

`score` is the evaluation `adapt.py` records each round (the same env seed, episodes and readings), for any policies
in one process. An exported RMA student gets the history its task would give it, built from what the policy observes:
with noisy, late readings, the history holds those readings too.
"""

import json
from pathlib import Path
from typing import Literal, cast

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from arena import evaluate, make_env, task  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from sensors import Sensors  # noqa: E402
from sim import Sim  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from oamt.cli.eval import ExportedPolicy, Policy, load_policy, task_cfgs  # noqa: E402

COMMAND = slice(9, 12)  # of the policy's observation; the history leaves it out
RMA_TASK = "Oamt-Bench-Rough-RandFriction-Rma-Adapt-AnymalD"
app = cyclopts.App()


class WithHistory:
    """An exported RMA student on an env without a `history` group: the last policy observations, oldest first.

    As Isaac Lab's buffer, a robot's history is filled with its first observation after a reset.
    """

    def __init__(self, module: torch.jit.ScriptModule, env: RslRlVecEnvWrapper) -> None:
        self.module, self.base = module, cast(ManagerBasedRLEnv, env.unwrapped)
        self.history: torch.Tensor | None = None

    def __call__(self, obs: TensorDict) -> torch.Tensor:
        policy = obs["policy"]
        row = torch.cat([policy[:, : COMMAND.start], policy[:, COMMAND.stop :]], 1)[:, None]
        if self.history is None:
            self.history = row.repeat(1, self.module.history_shape[0], 1)
        fresh = (self.base.episode_length_buf == 0)[:, None, None]
        self.history = torch.where(fresh, row, torch.cat([self.history[:, 1:], row], 1))
        return self.module(policy, self.history)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass


def load(env: RslRlVecEnvWrapper, path: str, device: str) -> Policy | WithHistory:
    policy = load_policy(env, path, device)
    if isinstance(policy, ExportedPolicy) and "history" in policy.groups:
        return WithHistory(policy.module, env)
    return policy


@app.command
def score(
    ground: str,
    out: Path,
    policies: list[str],
    *,
    num_envs: int = 256,
    readings: Literal["exact", "shifted"] = "shifted",
    height: Literal["surface", "feet"] = "feet",
    delay: int = 1,
    env_seed: int = 1,
    seeds: tuple[int, ...] = (42,),
) -> None:
    """Score `label=path` policies on an arena's ground as `adapt.py` scores a round, one after the other.

    Args:
        ground: The arena's ground.
        out: JSON of the results.
        policies: Checkpoints with their run's `params/agent.yaml` beside them, or TorchScript exports.
        num_envs: Episodes per evaluation.
        readings: `shifted`: noisy readings, `delay` control steps late; `exact`: the task's own observations.
        height: What the readings' height counts from.
        delay: Of the readings [control steps].
        env_seed: `adapt.py`'s `--seed`, which seeds the environment.
        seeds: Of the episodes; `adapt.py` evaluates with 42.
    """
    device, scene = "cuda:0", out.with_suffix(".xml").resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    override = f"env.sim.physics.solver_cfg.save_to_mjcf={scene}"
    cfg, _ = task_cfgs(task(ground), None, device, (override,))
    cfg.seed = env_seed
    rows = []
    with launch_simulation(cfg, {"device": device}):
        env = make_env(ground, cfg, num_envs)
        sim = Sim(scene, device)
        for entry in policies:
            label, path = entry.split("=", 1)
            for seed in seeds:
                actor = load(env, path, device)
                legs = sim if height == "feet" else None
                sensors = None if readings == "exact" else Sensors(delay, slow=True, legs=legs)
                row = dict(ground=ground, policy=label, path=path, readings=readings, seed=seed)
                rows.append(row | evaluate(env, sim, actor, sensors, seed))
                print(json.dumps(rows[-1]), flush=True)  # noqa: T201
                out.write_text(json.dumps(rows, indent=1))
        env.close()


@app.command
def check(policy: Path, *, steps: int = 150, num_envs: int = 16) -> None:
    """`WithHistory` against the history of the RMA student's own task: the largest difference in the actions."""
    device = "cuda:0"
    cfg, _ = task_cfgs(RMA_TASK, None, device, ())
    cfg.scene.num_envs, cfg.seed = num_envs, 1
    cfg.observations.policy.enable_corruption = False  # the two groups draw their noise apart
    cfg.observations.history.enable_corruption = False
    cfg.episode_length_s = 1.5  # resets within the check
    with launch_simulation(cfg, {"device": device}):
        env = RslRlVecEnvWrapper(cast(ManagerBasedRLEnv, gym.make(RMA_TASK, cfg=cfg)))
        module = torch.jit.load(str(policy), map_location=device)
        mine, worst, resets = WithHistory(module, env), 0.0, 0
        with torch.inference_mode():
            env.reset()
            obs = env.get_observations()
            for _ in range(steps):
                action = module(obs["policy"], obs["history"])
                worst = max(worst, (mine(obs) - action).abs().max().item())
                obs, _, dones, _ = env.step(action)
                resets += int(dones.sum())
        env.close()
    print(json.dumps(dict(largest_action_difference=worst, resets=resets, steps=steps)))  # noqa: T201


if __name__ == "__main__":
    app()
