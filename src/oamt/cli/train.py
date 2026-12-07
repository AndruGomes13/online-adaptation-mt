"""Train with Isaac Lab's rsl_rl entrypoint (argparse: the launcher integration requires it)."""

import sys

import warp as wp

# Isaac Lab never differentiates through Warp; skipping adjoint codegen halves cold kernel builds.
wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402
from isaaclab_rl.entrypoints.backends import train_rsl_rl  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli._rsl_rl import create_rsl_rl_runner, resolve_checked  # noqa: E402

train_rsl_rl.create_rsl_rl_runner = create_rsl_rl_runner  # ty: ignore[invalid-assignment]  # custom runners (MBPO) by class name
train_rsl_rl.resolve_task_config = resolve_checked  # ty: ignore[invalid-assignment]  # refuse misspelt overrides


def main() -> int:
    return run_train_cli(sys.argv[1:])
