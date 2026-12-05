"""Outcome and metrics of the current strip crossing of each env (pure torch).

`start` begins a crossing in some envs; the first event decides its outcome and latches; metrics accumulate until
then. Events, in priority order:
`diverged` (non-finite state or sand blew up), `fell` (tilt or base height), `veered` (off the pit sideways),
`crossed` (base past the finish line), `stuck` (timeout).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from enum import IntEnum
from typing import cast

import torch

from oamt.strip.layout import StripLayout

GRAVITY = 9.81
FALL_GRAVITY_Z = -math.cos(math.radians(60.0))  # fell when tilted more than 60 deg
FALL_HEIGHT = 0.30  # [m] fell when the base is below this
SETTLE_TIME = 0.5  # [s] start-up time excluded from the approach speed error
APPROACH_END_MARGIN = 0.5  # [m] the approach window ends this far before the pit
MIN_COT_DISTANCE = 0.5  # [m] minimum progress with all feet on the pit for a cost of transport


class Outcome(IntEnum):
    NONE = 0
    CROSSED = 1
    FELL = 2
    VEERED = 3
    STUCK = 4
    DIVERGED = 5


OUTCOMES = [outcome.name.lower() for outcome in Outcome if outcome != Outcome.NONE]
METRICS = (
    "pit_progress_m",
    "approach_speed_error_mps",
    "pit_speed_mps",
    "pit_lowest_foot_z_m",
    "pit_cot",
)


class CrossingTracker:
    """Classifies and measures the current crossing of each env from per-step base, foot and joint state."""

    def __init__(
        self,
        layout: StripLayout,
        num_envs: int,
        dt: float,
        mass: float,
        device: torch.device | str = "cpu",
        pit_z: float | None = None,
        pit_edge: float = 0.0,
    ) -> None:
        self.layout = layout
        # the height the robot walks on over the pit; None: the dug floor, ramps included
        self.pit_z = pit_z
        # a pile's: `pit_z` slopes down to the runways over this from the pit's sides
        self.pit_edge = pit_edge
        self.dt = dt
        self.mass = mass
        n = num_envs
        self.speeds = torch.zeros(n, device=device)
        self.timeouts = torch.zeros(n, device=device)
        self.outcome = torch.zeros(n, dtype=torch.long, device=device)
        self.outcome_time = torch.full((n,), math.nan, device=device)
        self.max_x = torch.full((n,), -math.inf, device=device)
        self.n_approach = torch.zeros(n, device=device)
        self.approach_err = torch.zeros(n, device=device)
        self.n_pit = torch.zeros(n, device=device)
        self.pit_vx = torch.zeros(n, device=device)
        self.pit_energy = torch.zeros(n, device=device)
        self.pit_min_foot_z = torch.full((n,), math.inf, device=device)
        self.pit_x0 = torch.full((n,), math.nan, device=device)
        self.pit_x1 = torch.full((n,), math.nan, device=device)

    def start(self, env_ids: torch.Tensor, speeds: torch.Tensor, timeouts: torch.Tensor) -> None:
        """Begin a new crossing in `env_ids` at the commanded `speeds`, each `timeouts` [s] long."""
        self.speeds[env_ids], self.timeouts[env_ids] = speeds, timeouts
        self.outcome[env_ids] = Outcome.NONE
        for field, value in (
            (self.outcome_time, math.nan),
            (self.max_x, -math.inf),
            (self.n_approach, 0.0),
            (self.approach_err, 0.0),
            (self.n_pit, 0.0),
            (self.pit_vx, 0.0),
            (self.pit_energy, 0.0),
            (self.pit_min_foot_z, math.inf),
            (self.pit_x0, math.nan),
            (self.pit_x1, math.nan),
        ):
            field[env_ids] = value

    def update(
        self,
        t: torch.Tensor,
        pos: torch.Tensor,
        lin_vel_b: torch.Tensor,
        gravity_b: torch.Tensor,
        foot_pos: torch.Tensor,
        power: torch.Tensor,
        sand_diverged: torch.Tensor | None = None,
    ) -> None:
        """Advance one policy step.

        `t (N,)` is each env's time since its crossing began; positions are relative to the env origin, `pos (N, 3)`,
        `foot_pos (N, F, 3)`.
        """
        layout = self.layout
        x, y, z = pos.unbind(dim=1)
        finite = (
            torch.cat([pos, lin_vel_b, gravity_b, foot_pos.flatten(1)], dim=1).isfinite().all(dim=1)
        )
        diverged = ~finite if sand_diverged is None else ~finite | sand_diverged
        over_pit = (x >= 0.0) & (x <= layout.pit_length)
        events = [
            (Outcome.DIVERGED, diverged),
            (
                Outcome.FELL,
                (gravity_b[:, 2] > FALL_GRAVITY_Z)
                | (z - floor_z(layout, x, y, self.pit_z, self.pit_edge) < FALL_HEIGHT),
            ),
            (Outcome.VEERED, over_pit & (y.abs() > layout.pit_width / 2)),
            (Outcome.CROSSED, x > layout.finish_x),
            (Outcome.STUCK, t >= self.timeouts),
        ]
        active = self.outcome == Outcome.NONE
        for outcome, happened in events:
            new = (self.outcome == Outcome.NONE) & happened
            self.outcome[new] = outcome
            self.outcome_time[new] = t[new]
        # in place, here and below: a tensor made in a rollout's inference mode cannot be reset outside it
        self.max_x.copy_(torch.where(active & ~diverged, torch.maximum(self.max_x, x), self.max_x))

        active &= self.outcome == Outcome.NONE
        vx = lin_vel_b[:, 0]
        approach = active & (t >= SETTLE_TIME) & (x < -APPROACH_END_MARGIN)
        self.n_approach += approach
        self.approach_err += torch.where(approach, (self.speeds - vx).abs(), 0.0)

        foot_x = foot_pos[..., 0]
        on_pit = active & ((foot_x >= 0.0) & (foot_x <= layout.pit_length)).all(dim=1)
        self.n_pit += on_pit
        self.pit_vx += torch.where(on_pit, vx, 0.0)
        self.pit_energy += torch.where(on_pit, power * self.dt, 0.0)
        min_foot_z = torch.where(on_pit, foot_pos[..., 2].min(dim=1).values, math.inf)
        self.pit_min_foot_z.copy_(torch.minimum(self.pit_min_foot_z, min_foot_z))
        self.pit_x0.copy_(torch.where(on_pit & self.pit_x0.isnan(), x, self.pit_x0))
        self.pit_x1.copy_(torch.where(on_pit, x, self.pit_x1))

    def records(self, env_ids: torch.Tensor | None = None) -> list[dict[str, object]]:
        """One dict per env of `env_ids` (default all): speed, outcome, outcome time and metrics (NaN if undefined)."""

        def mean(total: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
            return torch.where(count > 0, total / count.clamp(min=1), math.nan)

        distance = self.pit_x1 - self.pit_x0
        columns = {
            "outcome_time_s": self.outcome_time,
            "pit_progress_m": self.max_x.clamp(min=0.0, max=self.layout.pit_length),
            "approach_speed_error_mps": mean(self.approach_err, self.n_approach),
            "pit_speed_mps": mean(self.pit_vx, self.n_pit),
            "pit_lowest_foot_z_m": torch.where(self.n_pit > 0, self.pit_min_foot_z, math.nan),
            "pit_cot": torch.where(
                distance >= MIN_COT_DISTANCE,
                self.pit_energy / (self.mass * GRAVITY * distance),
                math.nan,
            ),
        }
        ids = slice(None) if env_ids is None else env_ids
        lists = {name: values[ids].tolist() for name, values in columns.items()}
        speeds, outcomes = self.speeds[ids].tolist(), self.outcome[ids].tolist()
        return [
            {
                "speed": speed,
                "outcome": Outcome(outcome).name.lower(),
                **{k: v[i] for k, v in lists.items()},
            }
            for i, (speed, outcome) in enumerate(zip(speeds, outcomes, strict=True))
        ]


def floor_z(
    layout: StripLayout,
    x: torch.Tensor,
    y: torch.Tensor,
    pit_z: float | None = None,
    pit_edge: float = 0.0,
) -> torch.Tensor:
    """What the robot walks on at (`x`, `y`) in the pit's frame; zero outside the pit.

    Inside it: `pit_z`, sloped down over `pit_edge`, or with None the dug floor, ramps included.
    """

    def fraction(to_edge: torch.Tensor, ramp: float) -> torch.Tensor:
        return torch.ones_like(to_edge) if ramp == 0.0 else (to_edge / ramp).clamp(0.0, 1.0)

    to_end = torch.minimum(x, layout.pit_length - x)
    to_side = layout.pit_width / 2 - y.abs()
    if pit_z is not None:
        z = pit_z * fraction(torch.minimum(to_end, to_side), pit_edge)
    else:
        z = -layout.pit_depth * torch.minimum(
            fraction(to_end, layout.ramp_length), fraction(to_side, layout.side_ramp_length)
        )
    return torch.where((to_end >= 0.0) & (to_side >= 0.0), z, 0.0)


def _nanmean(values: Iterable[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return sum(finite) / len(finite) if finite else math.nan


def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
    """Outcome rates and metric means over `records`, as `Crossing/<name>` entries of an env's episode log."""
    entries = {
        f"Crossing/{o}": sum(r["outcome"] == o for r in records) / len(records) for o in OUTCOMES
    }
    return entries | {
        f"Crossing/{m}": _nanmean(cast(float, r[m]) for r in records) for m in METRICS
    }


def aggregate(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Per commanded speed: outcome rates and the mean of every metric over the envs where it is defined."""
    groups = defaultdict(list)
    for record in records:
        groups[record["speed"]].append(record)
    rows = []
    for speed, group in sorted(groups.items()):
        row: dict[str, object] = {"speed": speed, "n": len(group)}
        row |= {f"{o}_rate": sum(r["outcome"] == o for r in group) / len(group) for o in OUTCOMES}
        row |= {metric: _nanmean(r[metric] for r in group) for metric in METRICS}
        rows.append(row)
    return rows
