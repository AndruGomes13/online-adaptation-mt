"""Runners by class name (Isaac Lab 3.0.0's factory hard-codes the stock two), the CLIs' override check and commit."""

import dataclasses
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from isaaclab.utils import to_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from isaaclab_tasks.utils import resolve_task_config
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_callable


def check_overrides(env_cfg: object, agent_cfg: object, overrides: Sequence[str]) -> None:
    """Refuse an `env.` or `agent.` override of a field its config does not declare, or of an unset config.

    Isaac Lab's resolver sets such a field anyway, so a misspelt or renamed key would change nothing.
    """
    roots: dict[str, object] = {"env": env_cfg, "agent": agent_cfg}
    for override in overrides:
        key = override.split("=", 1)[0]
        root, _, path = key.partition(".")
        node: object = roots.get(root)
        # a selector (`physics=`), or a key Hydra handles
        if node is None or not path or key.endswith("+"):
            continue
        *parents, leaf = path.split(".")
        # a later override may have replaced a parent: then nothing to check
        for name in parents:
            node = node.get(name) if isinstance(node, Mapping) else getattr(node, name, None)
        if node is dataclasses.MISSING:
            raise ValueError(f"override {override!r} sets a field of an unset config")
        if dataclasses.is_dataclass(node) and leaf not in {
            f.name for f in dataclasses.fields(node)
        }:
            raise ValueError(f"unknown config field in override {override!r}")


def resolve_checked(
    task: str, agent_entry: str | None, play_mode: bool = False
) -> tuple[object, object]:
    """`resolve_task_config` on the overrides in `sys.argv`, as Isaac Lab's train and play call it, checked."""
    env_cfg, agent_cfg = resolve_task_config(task, agent_entry, play_mode=play_mode)
    check_overrides(env_cfg, agent_cfg, sys.argv[1:])
    return env_cfg, agent_cfg


def create_rsl_rl_runner(
    env: VecEnv, agent_cfg: RslRlOnPolicyRunnerCfg, log_dir: str | None = None
) -> OnPolicyRunner:
    runner = resolve_callable(agent_cfg.class_name)(
        env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device
    )
    assert isinstance(runner, OnPolicyRunner)
    return runner


def git_commit() -> str:
    """The checked-out commit, `-dirty` with uncommitted changes."""
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40"]
    done = subprocess.run(
        git, cwd=Path(__file__).parent, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()
