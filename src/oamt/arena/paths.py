"""Paths through the arena, steering along them, and the outcome and metrics of following one (pure torch).

A path is a polyline in its start frame: it starts at the origin facing +x, where the robot spawns. The robot either
faces along the path or keeps its start heading and walks the path sideways and backward. Each env follows one path
at one speed per episode. The command aims at the point `lookahead` ahead along the path (pure pursuit), but not past
the next corner (a waypoint where the path turns by more than `CORNER`): the robot walks to the corner and turns
there, nearly in place, instead of cutting it. It holds the heading with a proportional and integral term, as on the
strip; the integral only runs while the heading error is small, so the corners do not wind it up.

Each path point is on a turn or a straight: on a turn if the path's direction changes by more than `TURN_HEADING`
over `TURN_WINDOW` around it. The metrics split there: how closely and fast the robot follows the straights, and
the turns.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import cast

import torch
from isaaclab.utils.math import wrap_to_pi

from oamt.strip.metrics import MIN_COT_DISTANCE

SPACING = 0.02  # [m] between a path's points
SEARCH = 1.0  # [m] ahead of the last closest point, where the next one is looked for
TURN_WINDOW = 0.5  # [m] each side of a point
TURN_HEADING = 0.1  # [rad] of direction change over the window that makes it a turn
CORNER = 0.5  # [rad] a waypoint where the path turns more is a corner
PASS = 0.1  # [m] before a corner, where the aim moves on past it
GRAVITY = 9.81


@dataclass(frozen=True)
class PathSpec:
    name: str
    waypoints: tuple[tuple[float, float], ...]  # [m] in the start frame, from (0, 0)
    facing: bool = True  # the robot faces along the path; False: it keeps its start heading


def _arc(
    center: tuple[float, float], radius: float, start: float, sweep: float
) -> list[tuple[float, float]]:
    n = max(2, math.ceil(abs(sweep) * radius / SPACING))
    angles = [start + sweep * k / n for k in range(n + 1)]
    return [(center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)) for a in angles]


def mirrored(spec: PathSpec, name: str) -> PathSpec:
    """`spec` mirrored across its start's x axis: its left turns become right turns."""
    return PathSpec(name, tuple((x, -y) for x, y in spec.waypoints), spec.facing)


def square(half: float) -> PathSpec:
    """Out to the middle of a side, then once around a square of side `2 half` centred on the start, turning left."""
    h = half
    return PathSpec("square_left", ((0, 0), (h, 0), (h, h), (-h, h), (-h, -h), (h, -h), (h, 0)))


def circle(radius: float) -> PathSpec:
    """Out to a circle of `radius` round the start, then once around it, turning left."""
    return PathSpec("circle_left", ((0.0, 0.0), *_arc((0.0, 0.0), radius, 0.0, 2 * math.pi)))


SQUARE = square(1.4)
CIRCLE = circle(1.6)
PATHS: dict[str, PathSpec] = {
    spec.name: spec
    for spec in (
        SQUARE,
        mirrored(SQUARE, "square_right"),
        CIRCLE,
        mirrored(CIRCLE, "circle_right"),
        # forward, left, backward, right and forward again, facing +x
        PathSpec("square_sideways", SQUARE.waypoints, facing=False),
    )
}


class PathSet:
    """Paths resampled every `SPACING`, padded with their last point.

    `points (P, K, 2)`, `s (P, K)` [m] from the start, `turn (P, K)`, `stop (P, K)`: the first corner (or the end) at
    or after each point, and each path's `length (P,)`, `last (P,)` point index and `facing (P,)`.
    """

    def __init__(self, specs: Sequence[PathSpec], device: torch.device | str = "cpu") -> None:
        resampled = [_resample(spec.waypoints) for spec in specs]
        dense = [p for p, _ in resampled]
        k = max(len(p) for p in dense)
        self.names = [spec.name for spec in specs]
        self.points = torch.stack([torch.cat([p, p[-1:].expand(k - len(p), 2)]) for p in dense]).to(
            device
        )
        self.last = torch.tensor([len(p) - 1 for p in dense], device=device)
        stop = torch.empty(len(specs), k, dtype=torch.long)
        for i, (p, corners) in enumerate(resampled):
            stops = torch.tensor([*corners, len(p) - 1])
            stop[i] = stops[torch.searchsorted(stops, torch.arange(k).clamp(max=len(p) - 1))]
        self.stop = stop.to(device)
        step = (self.points[:, 1:] - self.points[:, :-1]).norm(dim=-1)
        self.s = torch.cat([torch.zeros_like(step[:, :1]), step.cumsum(dim=1)], dim=1)
        self.length = self.s[:, -1]
        self.turn = _turns(self.points, self.last)
        self.facing = torch.tensor([spec.facing for spec in specs], device=device)


def _resample(waypoints: Iterable[tuple[float, float]]) -> tuple[torch.Tensor, list[int]]:
    """Points about `SPACING` apart along the polyline, its first and last included, and the corners' indices."""
    w = torch.tensor(list(waypoints), dtype=torch.float)
    seg = w[1:] - w[:-1]
    cum = torch.cat([torch.zeros(1), seg.norm(dim=1).cumsum(0)])
    n = round(cum[-1].item() / SPACING)
    s = torch.linspace(0.0, cum[-1].item(), n + 1)
    i = (torch.searchsorted(cum, s, right=True) - 1).clamp(0, len(seg) - 1)
    frac = ((s - cum[i]) / (cum[i + 1] - cum[i]).clamp(min=1e-9))[:, None]
    heading = torch.atan2(seg[:, 1], seg[:, 0])
    bends = wrap_to_pi(heading[1:] - heading[:-1]).abs() > CORNER
    corners = [
        round(cum[j + 1].item() / cum[-1].item() * n) for j in bends.nonzero()[:, 0].tolist()
    ]
    return w[i] + frac * seg[i], corners


def _turns(points: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    """Whether the direction changes by more than `TURN_HEADING` over `TURN_WINDOW` on each side of each point."""
    k = points.shape[1]
    w = round(TURN_WINDOW / SPACING)
    index = torch.arange(k, device=points.device).minimum(last[:, None])
    ahead = (index + w).minimum(last[:, None])
    behind = (index - w).clamp(min=0)
    after = _direction(points, index, ahead)
    before = _direction(points, behind, index)
    # at the ends, where one side has no points, the other side's direction
    after, before = (
        torch.where(ahead > index, after, before),
        torch.where(behind < index, before, after),
    )
    return wrap_to_pi(after - before).abs() > TURN_HEADING


def _direction(points: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """The direction from point `i` to point `j` of each path, both `(P, K)`; zero where they coincide."""
    p = points.gather(1, i[..., None].expand(-1, -1, 2))
    q = points.gather(1, j[..., None].expand(-1, -1, 2))
    d = q - p
    return torch.atan2(d[..., 1], d[..., 0])


def closest(
    paths: PathSet, path: torch.Tensor, index: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    """The point of each env's path closest to `pos (N, 2)`, from `index` to `SEARCH` ahead: it never goes back."""
    window = torch.arange(round(SEARCH / SPACING) + 1, device=pos.device)
    candidates = (index[:, None] + window).minimum(paths.last[path][:, None])
    points = paths.points[path[:, None], candidates]
    return candidates.gather(1, (points - pos[:, None]).norm(dim=-1).argmin(dim=1, keepdim=True))[
        :, 0
    ]


def aim(paths: PathSet, path: torch.Tensor, index: torch.Tensor, lookahead: float) -> torch.Tensor:
    """The index of the point `lookahead` ahead of `index`, held at the next corner until the robot is `PASS` from it."""
    stop = paths.stop[path, (index + round(PASS / SPACING)).minimum(paths.last[path])]
    return (index + round(lookahead / SPACING)).minimum(stop)


def off_path(
    paths: PathSet, path: torch.Tensor, index: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    """How far each env's `pos (N, 2)` is from its path, from `SEARCH` behind `index` up to it.

    `index` (`closest`) never goes back, but a robot may slide back along the path, which is not an error across it.
    """
    window = torch.arange(round(SEARCH / SPACING) + 1, device=pos.device)
    points = paths.points[path[:, None], (index[:, None] - window).clamp(min=0)]
    return (points - pos[:, None]).norm(dim=-1).amin(dim=1)


def pursue(
    paths: PathSet,
    path: torch.Tensor,
    index: torch.Tensor,
    pos: torch.Tensor,
    heading: torch.Tensor,
    speed: torch.Tensor,
    lookahead: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The base-frame velocity `(N, 2)` toward the point `lookahead` ahead of `index`, and the heading error.

    In the start frame. The point stops at the next corner until the robot is `PASS` from it. Facing along the path,
    the robot walks forward toward that point, slowing as cos^4 of the heading error so that it turns nearly in place
    before it walks off; otherwise it keeps heading 0 and walks toward the point in any direction.
    """
    to_target = paths.points[path, aim(paths, path, index, lookahead)] - pos
    facing = paths.facing[path]
    target = torch.where(facing, torch.atan2(to_target[:, 1], to_target[:, 0]), 0.0)
    error = wrap_to_pi(target - heading)
    forward = speed * torch.cos(error).clamp(min=0.0) ** 4
    # toward the point, in the base frame
    c, s = torch.cos(heading), torch.sin(heading)
    unit = to_target / to_target.norm(dim=1, keepdim=True).clamp(min=1e-6)
    sideways = speed[:, None] * torch.stack(
        (c * unit[:, 0] + s * unit[:, 1], -s * unit[:, 0] + c * unit[:, 1]), dim=1
    )
    velocity = torch.where(
        facing[:, None], torch.stack((forward, torch.zeros_like(forward)), dim=1), sideways
    )
    return velocity, error


class Outcome(IntEnum):
    NONE = 0
    DONE = 1
    FELL = 2
    LEFT = 3  # left the arena
    STUCK = 4  # out of time
    DIVERGED = 5


OUTCOMES = [outcome.name.lower() for outcome in Outcome if outcome != Outcome.NONE]
METRICS = (
    "progress",
    "time_ratio",
    "cross_track_m",
    "cross_track_max_m",
    "turn_cross_track_m",
    "straight_speed_mps",
    "turn_speed_mps",
    "lin_vel_error_mps",
    "yaw_rate_error_radps",
    "yaw_drift_radps",
    "cot",
)


class PathTracker:
    """The outcome and metrics of each env's current run along its path, from per-step progress and base state."""

    def __init__(
        self,
        paths: PathSet,
        num_envs: int,
        dt: float,
        mass: float,
        device: torch.device | str = "cpu",
    ) -> None:
        self.paths, self.dt, self.mass = paths, dt, mass
        n = num_envs
        self.path = torch.zeros(n, dtype=torch.long, device=device)
        self.speed = torch.zeros(n, device=device)
        self.timeout = torch.zeros(n, device=device)
        self.outcome = torch.zeros(n, dtype=torch.long, device=device)
        self.outcome_time = torch.full((n,), math.nan, device=device)
        self.s = torch.zeros(n, device=device)
        # per straight (0) and turn (1): steps, cross-track sum, progress
        self.steps = torch.zeros(n, 2, device=device)
        self.cross_track = torch.zeros(n, 2, device=device)
        self.progress = torch.zeros(n, 2, device=device)
        self.max_cross_track = torch.zeros(n, device=device)
        # sums over all steps: linear and yaw-rate tracking error, energy; on the straights: the signed yaw-rate error
        self.sums = torch.zeros(n, 4, device=device)

    def start(
        self, env_ids: torch.Tensor, path: torch.Tensor, speed: torch.Tensor, timeout: torch.Tensor
    ) -> None:
        """Begin a run along `path` at `speed` in `env_ids`, `timeout` [s] long."""
        self.path[env_ids], self.speed[env_ids], self.timeout[env_ids] = path, speed, timeout
        self.outcome[env_ids] = Outcome.NONE
        self.outcome_time[env_ids] = math.nan
        for field in (
            self.s,
            self.steps,
            self.cross_track,
            self.progress,
            self.max_cross_track,
            self.sums,
        ):
            field[env_ids] = 0.0

    def update(
        self,
        t: torch.Tensor,
        index: torch.Tensor,
        pos: torch.Tensor,
        *,
        arrived: float,
        fell: torch.Tensor,
        left: torch.Tensor,
        diverged: torch.Tensor,
        lin_vel_error: torch.Tensor,
        yaw_rate_error: torch.Tensor,
        power: torch.Tensor,
    ) -> None:
        """Advance one step.

        `t` [s] since the run began, the closest path point `index` and the base `pos (N, 2)`, both in the start
        frame; arriving within `arrived` [m] of the path's end finishes it. `lin_vel_error` is the base's planar speed
        off the command's, `yaw_rate_error` its yaw rate minus the command's: on the straights, where the command holds
        the heading, that is the robot's own turning.
        """
        paths, path = self.paths, self.path
        cross_track = off_path(paths, path, index, pos)
        end = paths.points[path, paths.last[path]]
        s = paths.s[path, index]
        done = ((pos - end).norm(dim=1) < arrived) & (s > paths.length[path] - 2 * arrived)
        events = [
            (Outcome.DIVERGED, diverged),
            (Outcome.FELL, fell),
            (Outcome.LEFT, left),
            (Outcome.DONE, done),
            (Outcome.STUCK, t >= self.timeout),
        ]
        active = self.outcome == Outcome.NONE
        for outcome, happened in events:
            new = (self.outcome == Outcome.NONE) & happened
            self.outcome[new] = outcome
            self.outcome_time[new] = t[new]
        # this step counts if the run was still on at its start; a diverged state counts for nothing (its NaNs too)
        active &= ~diverged
        turn = paths.turn[path, index].long()
        one_hot = torch.nn.functional.one_hot(turn, 2).bool() & active[:, None]
        self.steps += one_hot
        self.cross_track += torch.where(one_hot, cross_track[:, None], 0.0)
        self.progress += torch.where(one_hot, (s - self.s)[:, None], 0.0)
        self.s.copy_(torch.where(active, s, self.s))
        self.max_cross_track.copy_(
            torch.where(active, self.max_cross_track.maximum(cross_track), self.max_cross_track)
        )
        straight = active & (turn == 0)
        sample = torch.stack(
            (
                lin_vel_error,
                yaw_rate_error.abs(),
                power * self.dt,
                torch.where(straight, yaw_rate_error, 0.0),
            ),
            dim=1,
        )
        self.sums += torch.where(active[:, None], sample, 0.0)

    def records(self, env_ids: torch.Tensor | None = None) -> list[dict[str, object]]:
        """One dict per env of `env_ids` (default all): path, speed, outcome, outcome time and metrics.

        A metric is NaN where it is undefined.
        """

        def mean(total: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
            return torch.where(count > 0, total / count.clamp(min=1), math.nan)

        paths, path = self.paths, self.path
        nominal = paths.length[path] / self.speed
        steps = self.steps.sum(dim=1)
        lin, yaw, energy, drift = self.sums.unbind(dim=1)
        columns = {
            "outcome_time_s": self.outcome_time,
            "progress": self.s / paths.length[path],
            "time_ratio": torch.where(
                self.outcome == Outcome.DONE, self.outcome_time / nominal, math.nan
            ),
            "cross_track_m": mean(self.cross_track[:, 0], self.steps[:, 0]),
            "cross_track_max_m": torch.where(steps > 0, self.max_cross_track, math.nan),
            "turn_cross_track_m": mean(self.cross_track[:, 1], self.steps[:, 1]),
            "straight_speed_mps": mean(self.progress[:, 0], self.steps[:, 0] * self.dt),
            "turn_speed_mps": mean(self.progress[:, 1], self.steps[:, 1] * self.dt),
            "lin_vel_error_mps": mean(lin, steps),
            "yaw_rate_error_radps": mean(yaw, steps),
            "yaw_drift_radps": mean(drift, self.steps[:, 0]),
            "cot": torch.where(
                self.s >= MIN_COT_DISTANCE, energy / (self.mass * GRAVITY * self.s), math.nan
            ),
        }
        ids = slice(None) if env_ids is None else env_ids
        lists = {name: values[ids].tolist() for name, values in columns.items()}
        names = [paths.names[p] for p in path[ids].tolist()]
        speeds, outcomes = self.speed[ids].tolist(), self.outcome[ids].tolist()
        return [
            {
                "path": name,
                "speed": speed,
                "outcome": Outcome(outcome).name.lower(),
                **{k: v[i] for k, v in lists.items()},
            }
            for i, (name, speed, outcome) in enumerate(zip(names, speeds, outcomes, strict=True))
        ]


def _nanmean(values: Iterable[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return sum(finite) / len(finite) if finite else math.nan


def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
    """Outcome rates and metric means, as `Path/<name>` entries of an env's episode log.

    Also per path, `Path/<path>/done` and `Path/<path>/time_ratio`: left and right turns side by side.
    """
    log = {f"Path/{o}": sum(r["outcome"] == o for r in records) / len(records) for o in OUTCOMES}
    log |= {f"Path/{m}": _nanmean(cast(float, r[m]) for r in records) for m in METRICS}
    by_path = defaultdict(list)
    for record in records:
        by_path[record["path"]].append(record)
    for name, runs in by_path.items():
        log[f"Path/{name}/done"] = sum(r["outcome"] == "done" for r in runs) / len(runs)
        log[f"Path/{name}/time_ratio"] = _nanmean(cast(float, r["time_ratio"]) for r in runs)
    return log
