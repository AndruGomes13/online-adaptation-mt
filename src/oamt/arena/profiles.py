"""Open-loop command profiles in the arena and how well the robot tracks them (pure torch).

A profile is a sequence of segments, each a constant (vx, vy, yaw rate) command in the base frame for a fixed time;
no controller closes the loop, so every policy gets the same commands. Each env runs one profile per episode, from
the arena's centre. The profiles stay inside the arena when tracked exactly: turning in place, one full circle each
(so that one circle's drift does not carry the robot out on the next), and walks that come back.

Per segment the run completed, over its steady part (`SETTLE` after its start to its end): the mean planar velocity's
distance from the commanded one and the mean yaw rate minus the commanded one (signed, so a turning bias shows). And the
response time: from the segment's start until the velocity, smoothed over `SMOOTHING`, has gone `RESPONDED` of the way
from where it was at that start to this command, along the step from the previous command (what the step does not change
does not count). It is capped at `RESPONSE_CAP`, which a run that never responds counts. A robot that is already there,
as one that never moved is when told to stop, has nothing to respond to and gets no response time. The smoothing
adds its own lag: a robot that matched each command at once would still take about 0.3 s, and the step the new
command acts in counts too (one control step). The step mixes m/s and rad/s: a robot that turns onto a circle at once
but speeds up slowly has partly responded.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import cast

import torch

SETTLE = 1.0  # [s] after a segment's start, where its steady part begins
SMOOTHING = 0.2  # [s] time constant of the smoothed velocity the response time reads
RESPONDED = 0.8  # of the step: this far along it, the robot has responded
RESPONSE_CAP = 2.0  # [s] no longer than the shortest segment with a step
MIN_STEP = 0.2  # [m/s, rad/s] a robot closer than this to the new command has no response time


@dataclass(frozen=True)
class Segment:
    name: str
    duration: float  # [s]
    command: tuple[float, float, float]  # (vx [m/s], vy [m/s], yaw rate [rad/s]) in the base frame


@dataclass(frozen=True)
class Profile:
    name: str
    segments: tuple[Segment, ...]

    @property
    def duration(self) -> float:
        return sum(s.duration for s in self.segments)


def _stand(duration: float = 1.0) -> Segment:
    return Segment("stand", duration, (0.0, 0.0, 0.0))


def _circle(speed: float, yaw_rate: float) -> Segment:
    """Once around a circle of radius `speed / |yaw_rate|`."""
    return Segment(
        f"arc_{speed:g}_{yaw_rate:+g}", 2 * math.pi / abs(yaw_rate), (speed, 0.0, yaw_rate)
    )


def _turn(yaw_rate: float, duration: float = 4.0) -> Segment:
    return Segment(f"turn_{yaw_rate:+g}", duration, (0.0, 0.0, yaw_rate))


PROFILES: dict[str, Profile] = {
    p.name: p
    for p in (
        Profile("turn", (_stand(), _turn(0.5), _turn(1.0), _turn(-0.5), _turn(-1.0))),
        Profile("circle_left_slow", (_stand(), _circle(0.5, 0.5))),
        Profile("circle_right_slow", (_stand(), _circle(0.5, -0.5))),
        Profile("circle_left_fast", (_stand(), _circle(1.0, 1.0))),
        Profile("circle_right_fast", (_stand(), _circle(1.0, -1.0))),
        Profile(
            "start_stop",
            (
                _stand(),
                Segment("forward_1", 2.0, (1.0, 0.0, 0.0)),
                Segment("stop_from_forward", 2.0, (0, 0, 0)),
            ),
        ),
        Profile(
            "backward",
            (
                _stand(),
                Segment("backward_0.5", 4.0, (-0.5, 0.0, 0.0)),
                Segment("stop_from_backward", 2.0, (0, 0, 0)),
            ),
        ),
        Profile(
            "sideways",
            (
                _stand(),
                Segment("left_0.5", 3.0, (0.0, 0.5, 0.0)),
                Segment("right_0.5", 6.0, (0.0, -0.5, 0.0)),
                Segment("left_0.5_from_right", 3.0, (0.0, 0.5, 0.0)),
            ),
        ),
    )
}


def exact_track(
    profile: Profile, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, spacing: float = 0.1
) -> list[tuple[float, float]]:
    """Where a robot at `(x, y)` facing `yaw` goes tracking `profile` exactly: a point every `spacing` [m]."""
    dt, points, travelled = 0.01, [(x, y)], 0.0
    for segment in profile.segments:
        vx, vy, wz = segment.command
        for _ in range(round(segment.duration / dt)):
            x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
            yaw += wz * dt
            travelled += math.hypot(vx, vy) * dt
            if travelled >= spacing:
                points.append((x, y))
                travelled = 0.0
    return points


class ProfileSet:
    """Profiles as tensors, padded with zero-length segments.

    `start (Q, S)` and `end (Q, S)` [s] of each segment, its `command (Q, S, 3)`, the `direction (Q, S, 3)` of the step
    to it from the segment before (zero for the first), and each profile's `duration (Q,)`.
    """

    def __init__(self, profiles: Sequence[Profile], device: torch.device | str = "cpu") -> None:
        s = max(len(p.segments) for p in profiles)
        self.names = [p.name for p in profiles]
        self.segment_names = [[seg.name for seg in p.segments] for p in profiles]
        durations = torch.zeros(len(profiles), s)
        self.command = torch.zeros(len(profiles), s, 3, device=device)
        for i, p in enumerate(profiles):
            durations[i, : len(p.segments)] = torch.tensor([seg.duration for seg in p.segments])
            self.command[i, : len(p.segments)] = torch.tensor([seg.command for seg in p.segments])
        self.end = durations.cumsum(dim=1).to(device)
        self.start = self.end - durations.to(device)
        self.duration = self.end[:, -1]
        step = self.command.diff(dim=1, prepend=self.command[:, :1])
        self.direction = torch.nn.functional.normalize(step, dim=-1)

    def segment(self, profile: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """The segment each env is in at `t` [s].

        Past the profile's end: the slot after its last segment, or the last itself in the longest profiles.
        """
        ends = self.end[profile]
        return (ends <= t[:, None]).sum(dim=1).clamp(max=ends.shape[1] - 1)


class Outcome(IntEnum):
    NONE = 0
    DONE = 1
    FELL = 2
    LEFT = 3  # left the arena
    DIVERGED = 4


OUTCOMES = [outcome.name.lower() for outcome in Outcome if outcome != Outcome.NONE]
SEGMENT_METRICS = ("speed_error_mps", "yaw_rate_error_radps", "response_s")


class ProfileTracker:
    """The outcome of each env's current profile and, per segment, how well the robot tracked it."""

    def __init__(
        self, profiles: ProfileSet, num_envs: int, dt: float, device: torch.device | str = "cpu"
    ) -> None:
        self.profiles, self.dt = profiles, dt
        n, s = num_envs, profiles.command.shape[1]
        self.profile = torch.zeros(n, dtype=torch.long, device=device)
        self.outcome = torch.zeros(n, dtype=torch.long, device=device)
        self.outcome_time = torch.full((n,), math.nan, device=device)
        self.smoothed = torch.zeros(n, 3, device=device)
        self.segment = torch.full((n,), -1, device=device)
        self.entry = torch.zeros(n, 3, device=device)  # the smoothed velocity as the segment began
        # per segment: how far along its step the command was as it began, steady steps, sums of the velocity (vx, vy,
        # yaw rate), the response time
        self.gap = torch.zeros(n, s, device=device)
        self.steps = torch.zeros(n, s, device=device)
        self.sums = torch.zeros(n, s, 3, device=device)
        self.response = torch.full((n, s), math.nan, device=device)

    def start(self, env_ids: torch.Tensor, profile: torch.Tensor) -> None:
        self.profile[env_ids] = profile
        self.outcome[env_ids] = Outcome.NONE
        self.outcome_time[env_ids] = math.nan
        self.segment[env_ids] = -1
        for field in (self.smoothed, self.entry, self.gap, self.steps, self.sums):
            field[env_ids] = 0.0
        self.response[env_ids] = math.nan

    def update(
        self,
        t: torch.Tensor,
        velocity: torch.Tensor,
        *,
        fell: torch.Tensor,
        left: torch.Tensor,
        diverged: torch.Tensor,
    ) -> None:
        """Advance one step: `t` [s] since the profile began, the base's `velocity (N, 3)`: vx, vy, yaw rate."""
        profiles, profile = self.profiles, self.profile
        events = [
            (Outcome.DIVERGED, diverged),
            (Outcome.FELL, fell),
            (Outcome.LEFT, left),
            (Outcome.DONE, t >= profiles.duration[profile]),
        ]
        active = self.outcome == Outcome.NONE
        for outcome, happened in events:
            new = (self.outcome == Outcome.NONE) & happened
            self.outcome[new] = outcome
            self.outcome_time[new] = t[new]
        active &= ~diverged
        segment = profiles.segment(profile, t)
        start = profiles.start[profile, segment]
        command = profiles.command[profile, segment]
        direction = profiles.direction[profile, segment]
        begins = (active & (segment != self.segment)).nonzero()[:, 0]
        self.segment[begins] = segment[begins]
        self.entry[begins] = self.smoothed[begins]
        gap = ((command - self.entry) * direction).sum(dim=1)
        self.gap[begins, segment[begins]] = gap[begins]
        alpha = self.dt / (SMOOTHING + self.dt)
        self.smoothed.copy_(
            torch.where(active[:, None], self.smoothed + alpha * (velocity - self.smoothed), 0.0)
        )
        steady = active & (t - start >= SETTLE)
        one_hot = torch.nn.functional.one_hot(segment, self.steps.shape[1]).bool() & steady[:, None]
        self.steps += one_hot
        self.sums += torch.where(one_hot[..., None], velocity[:, None], 0.0)
        # the response: the first time RESPONDED of the gap is closed
        closed = ((self.smoothed - self.entry) * direction).sum(dim=1)
        first = (
            active
            & (gap >= MIN_STEP)
            & (closed >= RESPONDED * gap)
            & self.response.gather(1, segment[:, None])[:, 0].isnan()
        )
        rows = first.nonzero()[:, 0]
        self.response[rows, segment[rows]] = (t - start)[rows]

    def records(self, env_ids: torch.Tensor | None = None) -> list[dict[str, object]]:
        """One dict per env of `env_ids` (default all): profile, outcome, outcome time, and per segment metrics.

        Each segment has its name, command and metrics. The steady errors are NaN where the run ended before the segment
        did: the steps on the way to a fall are not steady. The response time is NaN where there was nothing to respond
        to, or the run ended before it responded or reached `RESPONSE_CAP`.
        """
        profiles, p = self.profiles, self.profile
        steps = self.steps[..., None]
        completed = self.outcome_time[:, None] >= profiles.end[p]
        mean = torch.where(
            completed[..., None] & (steps > 0), self.sums / steps.clamp(min=1), math.nan
        )
        command = profiles.command[p]
        speed_error = (mean[..., :2] - command[..., :2]).norm(dim=-1)
        yaw_error = mean[..., 2] - command[..., 2]
        capped = self.outcome_time[:, None] >= profiles.start[p] + RESPONSE_CAP
        never = capped & (self.gap >= MIN_STEP) & self.response.isnan()
        response = torch.where(never, RESPONSE_CAP, self.response.clamp(max=RESPONSE_CAP))
        ids = slice(None) if env_ids is None else env_ids
        columns = [x[ids].tolist() for x in (command, speed_error, yaw_error, response)]
        rows: list[dict[str, object]] = []
        for row, (q, outcome, time) in enumerate(
            zip(
                p[ids].tolist(),
                self.outcome[ids].tolist(),
                self.outcome_time[ids].tolist(),
                strict=True,
            )
        ):
            cmd, err, yaw, resp = (c[row] for c in columns)
            segments = [
                {
                    "name": name,
                    "command": cmd[k],
                    "speed_error_mps": err[k],
                    "yaw_rate_error_radps": yaw[k],
                    "response_s": resp[k],
                }
                for k, name in enumerate(profiles.segment_names[q])
            ]
            rows.append(
                {
                    "profile": profiles.names[q],
                    "outcome": Outcome(outcome).name.lower(),
                    "outcome_time_s": time,
                    "segments": segments,
                }
            )
        return rows


def _nanmean(values: list[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return sum(finite) / len(finite) if finite else math.nan


def segment_means(records: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    """Per segment name (stands left out): the mean of each metric over every run of it."""
    values: defaultdict[str, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        for segment in cast(list[dict[str, object]], record["segments"]):
            if segment["name"] != "stand":
                for metric in SEGMENT_METRICS:
                    values[cast(str, segment["name"])][metric].append(cast(float, segment[metric]))
    return {name: {m: _nanmean(v) for m, v in metrics.items()} for name, metrics in values.items()}


def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
    """Outcome rates and per-segment metric means, as `Tracking/<name>` entries of an env's episode log.

    Also each metric's mean over all segments: for the yaw-rate error, of its size.
    """
    log = {
        f"Tracking/{o}": sum(r["outcome"] == o for r in records) / len(records) for o in OUTCOMES
    }
    means = segment_means(records)
    for name, metrics in means.items():
        log |= {f"Tracking/{name}/{m}": v for m, v in metrics.items()}
    for metric in SEGMENT_METRICS:
        values = [m[metric] for m in means.values()]
        if metric == "yaw_rate_error_radps":
            values = [abs(v) for v in values]
        log[f"Tracking/{metric}"] = _nanmean(values)
    return log
