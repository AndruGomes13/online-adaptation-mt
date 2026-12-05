"""Runners by class name (Isaac Lab 3.0.0's factory hard-codes the stock two) and the CLIs' override check."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import cast

from isaaclab.utils import to_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_callable


def check_overrides(env_cfg: object, agent_cfg: object, overrides: Sequence[str]) -> None:
    """Refuse an `env.` or `agent.` override of a field its config does not declare.

    Isaac Lab's resolver sets such a field anyway, so a misspelt or renamed key would change nothing.
    """
    roots: dict[str, object] = {"env": env_cfg, "agent": agent_cfg}
    for override in overrides:
        key = override.split("=", 1)[0]
        root, _, path = key.partition(".")
        node: object = roots.get(root)
        if node is None or not path or key.endswith("+"):  # a preset, or a key Hydra may add
            continue
        *parents, leaf = path.split(".")
        for name in parents:
            node = (
                cast("Mapping[str, object]", node)[name]
                if isinstance(node, Mapping)
                else getattr(node, name)
            )
        if dataclasses.is_dataclass(node) and leaf not in {
            f.name for f in dataclasses.fields(node)
        }:
            raise ValueError(f"unknown config field in override {override!r}")


def create_rsl_rl_runner(
    env: VecEnv, agent_cfg: RslRlOnPolicyRunnerCfg, log_dir: str | None = None
) -> OnPolicyRunner:
    runner = resolve_callable(agent_cfg.class_name)(
        env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device
    )
    assert isinstance(runner, OnPolicyRunner)
    return runner
