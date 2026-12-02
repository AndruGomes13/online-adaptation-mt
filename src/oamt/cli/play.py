"""Play a checkpoint with Isaac Lab's rsl_rl entrypoint (argparse: the launcher integration requires it)."""

import sys

import warp as wp

wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402

import oamt.tasks  # noqa: E402, F401


def main() -> int:
    return run_play_cli(sys.argv[1:])
