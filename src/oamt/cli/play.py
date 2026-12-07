"""Play a checkpoint with Isaac Lab's rsl_rl entrypoint."""

import sys

import warp as wp

wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402
from isaaclab_rl.entrypoints.backends import play_rsl_rl  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli._rsl_rl import create_rsl_rl_runner, resolve_checked  # noqa: E402

play_rsl_rl.create_rsl_rl_runner = create_rsl_rl_runner  # ty: ignore[invalid-assignment]  # custom runners (MBPO) by class name
play_rsl_rl.resolve_task_config = resolve_checked  # ty: ignore[invalid-assignment]  # refuse misspelt overrides


def main() -> int:
    return run_play_cli(sys.argv[1:])
