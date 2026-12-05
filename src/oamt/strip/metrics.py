"""Outcome and metrics of one strip crossing per env (pure torch).

The first event decides the outcome and latches; metrics accumulate until then. Events, in priority order:
`diverged` (non-finite state or sand blew up), `fell` (tilt or base height), `veered` (off the pit sideways),
`crossed` (base past the finish line), `stuck` (timeout).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from enum import IntEnum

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
    """Classifies and measures one crossing per env from per-step base, foot and joint state."""

    def __init__(
        self,
        layout: StripLayout,
        speeds: torch.Tensor,
        timeouts: torch.Tensor,
        dt: float,
        mass: float,
        pit_z: float | None = None,
    ) -> None:
        self.layout = layout
        self.pit_z = (
            pit_z  # the height the robot walks on over the pit; None: the dug floor, ramps included
        )
        self.speeds = speeds
        self.timeouts = timeouts
        self.dt = dt
        self.mass = mass
        n, device = len(speeds), speeds.device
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

    @property
    def done(self) -> bool:
        return bool((self.outcome != Outcome.NONE).all())

    def update(
        self,
        t: float,
        pos: torch.Tensor,
        lin_vel_b: torch.Tensor,
        gravity_b: torch.Tensor,
        foot_pos: torch.Tensor,
        power: torch.Tensor,
        sand_diverged: torch.Tensor | None = None,
    ) -> None:
        """Advance one policy step; positions relative to the env origin, `pos (N, 3)`, `foot_pos (N, F, 3)`."""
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
                (gravity_b[:, 2] > FALL_GRAVITY_Z) | (z - self._floor_z(x, y) < FALL_HEIGHT),
            ),
            (Outcome.VEERED, over_pit & (y.abs() > layout.pit_width / 2)),
            (Outcome.CROSSED, x > layout.finish_x),
            (Outcome.STUCK, t >= self.timeouts),
        ]
        active = self.outcome == Outcome.NONE
        for outcome, happened in events:
            new = (self.outcome == Outcome.NONE) & happened
            self.outcome[new] = outcome
            self.outcome_time[new] = t
        self.max_x = torch.where(active & ~diverged, torch.maximum(self.max_x, x), self.max_x)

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
        self.pit_min_foot_z = torch.minimum(self.pit_min_foot_z, min_foot_z)
        self.pit_x0 = torch.where(on_pit & self.pit_x0.isnan(), x, self.pit_x0)
        self.pit_x1 = torch.where(on_pit, x, self.pit_x1)

    def _floor_z(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """What the robot walks on: `pit_z` or `StripLayout.floor_z` in torch over the pit, zero elsewhere."""
        layout = self.layout
        if self.pit_z is not None:
            over_pit = (x >= 0.0) & (x <= layout.pit_length)
            return torch.where(over_pit, self.pit_z, 0.0)

        def fraction(to_edge: torch.Tensor, ramp: float) -> torch.Tensor:
            return torch.ones_like(to_edge) if ramp == 0.0 else (to_edge / ramp).clamp(0.0, 1.0)

        to_end = torch.minimum(x, layout.pit_length - x)
        to_side = layout.pit_width / 2 - y.abs()
        depth = -layout.pit_depth * torch.minimum(
            fraction(to_end, layout.ramp_length), fraction(to_side, layout.side_ramp_length)
        )
        over_pit = (x >= 0.0) & (x <= layout.pit_length)
        return torch.where(over_pit, depth, 0.0)

    def records(self) -> list[dict[str, object]]:
        """One dict per env: speed, outcome, outcome time and metrics (NaN where undefined)."""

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
        lists = {name: values.tolist() for name, values in columns.items()}
        return [
            {
                "speed": speed,
                "outcome": Outcome(outcome).name.lower(),
                **{k: v[i] for k, v in lists.items()},
            }
            for i, (speed, outcome) in enumerate(
                zip(self.speeds.tolist(), self.outcome.tolist(), strict=True)
            )
        ]


def _nanmean(values: Iterable[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return sum(finite) / len(finite) if finite else math.nan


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
