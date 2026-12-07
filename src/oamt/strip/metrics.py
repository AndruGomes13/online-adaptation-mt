"""Outcome and metrics of the current strip crossing of each env (pure torch).

`start` begins a crossing in some envs; the first event decides its outcome and latches; metrics accumulate until
then. Events, in priority order:
`diverged` (non-finite state or sand blew up), `fell` (tilt or base height), `veered` (off the pit sideways),
`crossed` (base past the finish line), `stuck` (timeout).

Windows along the base's x: the entry, from just before the pit to `ENTRY_LENGTH` past the entry ramp, and the
steady state, from there to `STEADY_END_MARGIN` before the exit ramp (empty on a short pit). The speed error is
also binned by distance (`CURVE`): how a policy adapts as it walks into the material.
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
MIN_COT_DISTANCE = 0.5  # [m] minimum progress in a window for a cost of transport
ENTRY_LENGTH = 2.0  # [m] past the entry ramp, where the entry ends and the steady state begins
STEADY_END_MARGIN = 0.75  # [m] before the exit ramp, where the steady state ends
CURVE_START = -1.0  # [m] the first distance bin starts on the approach, as the curve's baseline
CURVE_BIN = 0.25  # [m]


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
    "entry_speed_error_mps",
    "steady_reached",
    "steady_speed_mps",
    "steady_speed_error_mps",
    "steady_lateral_speed_mps",
    "steady_yaw_rate_radps",
    "steady_cot",
    "steady_foot_z_m",
)
CURVE = "speed_error_curve_mps"  # per record: the mean speed error in each distance bin, NaN where not reached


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
        ramp = 0.0 if layout.elevated else layout.ramp_length
        self.entry_end = ramp + ENTRY_LENGTH
        self.steady_end = layout.pit_length - ramp - STEADY_END_MARGIN
        # left edges of the distance bins
        self.curve_x = torch.arange(CURVE_START, layout.pit_length, CURVE_BIN, device=device)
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
        self.n_entry = torch.zeros(n, device=device)
        self.entry_err = torch.zeros(n, device=device)
        self.n_steady = torch.zeros(n, device=device)
        self.steady_vx = torch.zeros(n, device=device)
        self.steady_err = torch.zeros(n, device=device)
        self.steady_vy = torch.zeros(n, device=device)
        self.steady_wz = torch.zeros(n, device=device)
        self.steady_energy = torch.zeros(n, device=device)
        self.steady_foot_z = torch.zeros(n, device=device)
        self.steady_x0 = torch.full((n,), math.nan, device=device)
        self.steady_x1 = torch.full((n,), math.nan, device=device)
        self.n_bin = torch.zeros(n, len(self.curve_x), device=device)
        self.bin_err = torch.zeros(n, len(self.curve_x), device=device)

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
            (self.n_entry, 0.0),
            (self.entry_err, 0.0),
            (self.n_steady, 0.0),
            (self.steady_vx, 0.0),
            (self.steady_err, 0.0),
            (self.steady_vy, 0.0),
            (self.steady_wz, 0.0),
            (self.steady_energy, 0.0),
            (self.steady_foot_z, 0.0),
            (self.steady_x0, math.nan),
            (self.steady_x1, math.nan),
            (self.n_bin, 0.0),
            (self.bin_err, 0.0),
        ):
            field[env_ids] = value

    def update(
        self,
        t: torch.Tensor,
        pos: torch.Tensor,
        lin_vel_b: torch.Tensor,
        ang_vel_b: torch.Tensor,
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

        err = (self.speeds - vx).abs()
        entry = active & (x >= -APPROACH_END_MARGIN) & (x < self.entry_end)
        self.n_entry += entry
        self.entry_err += torch.where(entry, err, 0.0)
        steady = active & (x >= self.entry_end) & (x <= self.steady_end)
        self.n_steady += steady
        for total, value in (
            (self.steady_vx, vx),
            (self.steady_err, err),
            (self.steady_vy, lin_vel_b[:, 1].abs()),
            (self.steady_wz, ang_vel_b[:, 2].abs()),
            (self.steady_energy, power * self.dt),
            (self.steady_foot_z, foot_pos[..., 2].min(dim=1).values),
        ):
            total += torch.where(steady, value, 0.0)
        self.steady_x0.copy_(torch.where(steady & self.steady_x0.isnan(), x, self.steady_x0))
        self.steady_x1.copy_(torch.where(steady, x, self.steady_x1))
        bin_x = x[:, None] - self.curve_x
        in_bin = active[:, None] & (bin_x >= 0.0) & (bin_x < CURVE_BIN)
        self.n_bin += in_bin
        self.bin_err += torch.where(in_bin, err[:, None], 0.0)

    def records(self, env_ids: torch.Tensor | None = None) -> list[dict[str, object]]:
        """One dict per env of `env_ids` (default all): speed, outcome, outcome time and metrics (NaN if undefined)."""

        def mean(total: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
            return torch.where(count > 0, total / count.clamp(min=1), math.nan)

        def cot(energy: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
            return torch.where(
                distance >= MIN_COT_DISTANCE, energy / (self.mass * GRAVITY * distance), math.nan
            )

        # NaN where the pit leaves no room for a steady state
        has_steady = 1.0 if self.steady_end > self.entry_end else math.nan
        columns = {
            "outcome_time_s": self.outcome_time,
            "pit_progress_m": self.max_x.clamp(min=0.0, max=self.layout.pit_length),
            "approach_speed_error_mps": mean(self.approach_err, self.n_approach),
            "pit_speed_mps": mean(self.pit_vx, self.n_pit),
            "pit_lowest_foot_z_m": torch.where(self.n_pit > 0, self.pit_min_foot_z, math.nan),
            "pit_cot": cot(self.pit_energy, self.pit_x1 - self.pit_x0),
            "entry_speed_error_mps": mean(self.entry_err, self.n_entry),
            "steady_reached": (self.n_steady > 0) * has_steady,
            "steady_speed_mps": mean(self.steady_vx, self.n_steady),
            "steady_speed_error_mps": mean(self.steady_err, self.n_steady),
            "steady_lateral_speed_mps": mean(self.steady_vy, self.n_steady),
            "steady_yaw_rate_radps": mean(self.steady_wz, self.n_steady),
            "steady_cot": cot(self.steady_energy, self.steady_x1 - self.steady_x0),
            "steady_foot_z_m": mean(self.steady_foot_z, self.n_steady),
            CURVE: mean(self.bin_err, self.n_bin),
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
    """Per commanded speed: outcome rates and the mean of every metric (each curve bin) where it is defined."""
    groups = defaultdict(list)
    for record in records:
        groups[record["speed"]].append(record)
    rows = []
    for speed, group in sorted(groups.items()):
        row: dict[str, object] = {"speed": speed, "n": len(group)}
        row |= {f"{o}_rate": sum(r["outcome"] == o for r in group) / len(group) for o in OUTCOMES}
        row |= {metric: _nanmean(r[metric] for r in group) for metric in METRICS}
        row[CURVE] = [
            _nanmean(b) for b in zip(*(cast(list[float], r[CURVE]) for r in group), strict=True)
        ]
        rows.append(row)
    return rows
