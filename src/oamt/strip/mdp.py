"""Termination terms of the strip task: the outcome of the current crossing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from oamt.strip.metrics import Outcome

if TYPE_CHECKING:
    from oamt.strip.crossing_env import StripEnv


def crossing_outcome(env: StripEnv, outcome: str) -> torch.Tensor:
    """Whether each env's crossing just ended with `outcome` (tracks the crossing once per step)."""
    env.track()
    return env.tracker.outcome == Outcome[outcome.upper()]
