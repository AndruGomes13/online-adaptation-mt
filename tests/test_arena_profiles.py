"""The arena's command profiles: their geometry, segment lookup, and the tracker's metrics."""

import math
from typing import cast

import pytest
import torch

from oamt.arena.profiles import (
    PROFILES,
    Outcome,
    ProfileSet,
    ProfileTracker,
    episode_log,
    segment_means,
)

NAMES = list(PROFILES)
SET = ProfileSet(list(PROFILES.values()))


def test_each_time_falls_in_its_segment_and_the_last_one_holds() -> None:
    p = torch.tensor([NAMES.index("turn")] * 4)
    # the turn profile: 1 s standing, then 4 s segments
    t = torch.tensor([0.0, 0.99, 1.0, 100.0])
    assert SET.segment(p, t).tolist() == [0, 0, 1, 4]


def _run(
    name: str, gain: float, lag: float, sway: float = 0.0, fall: float = math.inf, dt: float = 0.02
) -> dict[str, object]:
    """A robot following `gain` times the command with a first-order `lag` [s].

    Plus `sway` [m/s] sideways, until it falls at `fall` [s].
    """
    p = torch.tensor([NAMES.index(name)])
    tracker = ProfileTracker(SET, 1, dt)
    tracker.start(torch.tensor([0]), p)
    velocity, t = torch.zeros(1, 3), torch.zeros(1)
    no = torch.zeros(1, dtype=torch.bool)
    while tracker.outcome[0] == Outcome.NONE:
        command = SET.command[p, SET.segment(p, t)]
        velocity += dt / lag * (gain * command - velocity)
        t += dt
        moving = velocity + torch.tensor([0.0, sway, 0.0])
        tracker.update(t, moving, fell=t >= fall, left=no, diverged=no)
    return tracker.records()[0]


def test_turning_short_shows_in_the_yaw_error_and_a_slow_robot_responds_later() -> None:
    exact = segment_means([_run("turn", gain=1.0, lag=0.1)])
    short = segment_means([_run("turn", gain=0.8, lag=0.1)])
    slow = segment_means([_run("turn", gain=1.0, lag=0.4)])
    swaying = segment_means([_run("turn", gain=1.0, lag=0.1, sway=0.3)])
    assert exact["turn_+1"]["yaw_rate_error_radps"] == pytest.approx(0.0, abs=1e-3)
    assert short["turn_+1"]["yaw_rate_error_radps"] == pytest.approx(-0.2, abs=1e-3)
    assert short["turn_-1"]["yaw_rate_error_radps"] == pytest.approx(0.2, abs=1e-3)
    assert exact["turn_+1"]["speed_error_mps"] == pytest.approx(0.0, abs=1e-6)
    # the smoothed velocity goes 80% of a step: a few lags
    assert 0.1 < exact["turn_+0.5"]["response_s"] < slow["turn_+0.5"]["response_s"] < 2.0
    # a sideways sway the step does not change does not delay it
    assert swaying["turn_+0.5"]["response_s"] == exact["turn_+0.5"]["response_s"]
    # a robot at 80% goes from 0.4 to 0.8 rad/s on the step to 1, two thirds of the way: never, the cap
    assert short["turn_+1"]["response_s"] == pytest.approx(2.0)


def _segments(record: dict[str, object]) -> list[dict[str, float]]:
    return cast(list[dict[str, float]], record["segments"])


def test_a_robot_that_never_moves_does_not_respond_to_a_stop() -> None:
    _, go, stop = _segments(_run("start_stop", gain=0.0, lag=0.1))
    assert go["response_s"] == pytest.approx(2.0)
    assert math.isnan(stop["response_s"])
    # one that walks at half the speed does stop
    _, go, stop = _segments(_run("start_stop", gain=0.5, lag=0.1))
    assert go["response_s"] == pytest.approx(2.0)
    assert 0.1 < stop["response_s"] < 1.0


def test_a_segment_the_run_fell_in_has_no_steady_errors() -> None:
    # turning exactly; the fall is 0.5 s into the steady part of the second turn, which begins at 5 s
    segments = _segments(_run("turn", gain=1.0, lag=0.1, fall=6.5))
    assert segments[1]["yaw_rate_error_radps"] == pytest.approx(0.0, abs=1e-3)
    assert math.isnan(segments[2]["yaw_rate_error_radps"])
    assert math.isnan(segments[2]["speed_error_mps"])


def test_a_run_that_falls_counts_the_cap_only_where_it_reached_it() -> None:
    # standing still; the turn profile's segments start at 1, 5, 9 and 13 s
    record = _run("turn", gain=0.0, lag=0.1, fall=6.0)
    assert record["outcome"] == "fell"
    responses = [
        cast(float, s["response_s"]) for s in cast(list[dict[str, object]], record["segments"])
    ]
    assert math.isnan(responses[0])  # standing: no step
    assert responses[1] == pytest.approx(2.0)
    assert all(math.isnan(r) for r in responses[2:])


def test_the_episode_log_has_outcomes_and_every_segments_metrics() -> None:
    records = [_run(name, gain=0.9, lag=0.1) for name in ("start_stop", "backward")]
    assert [r["outcome"] for r in records] == ["done", "done"]
    assert records[0]["outcome_time_s"] == pytest.approx(PROFILES["start_stop"].duration, abs=0.03)
    log = episode_log(records)
    assert log["Tracking/done"] == 1.0
    assert log["Tracking/forward_1/speed_error_mps"] == pytest.approx(0.1, abs=1e-3)
    assert log["Tracking/backward_0.5/speed_error_mps"] == pytest.approx(0.05, abs=1e-3)
    assert "Tracking/stand/speed_error_mps" not in log
    assert log["Tracking/speed_error_mps"] > 0.0


def test_a_diverged_step_ends_the_run_and_leaves_its_completed_segments_as_they_were() -> None:
    p, dt = torch.tensor([NAMES.index("turn")]), 0.02
    tracker = ProfileTracker(SET, 1, dt)
    tracker.start(torch.tensor([0]), p)
    no = torch.zeros(1, dtype=torch.bool)
    t = torch.zeros(1)
    while t[0] < 7.0:  # through turn_+0.5 and into turn_+1's steady part, turning at 0.4 rad/s
        t += dt
        tracker.update(t, torch.tensor([[0.0, 0.0, 0.4]]), fell=no, left=no, diverged=no)
    tracker.update(t + dt, torch.full((1, 3), math.nan), fell=no, left=no, diverged=~no)
    record = tracker.records()[0]
    _, turn, unfinished, *_ = _segments(record)
    assert record["outcome"] == "diverged"
    assert turn["yaw_rate_error_radps"] == pytest.approx(-0.1, abs=1e-5)
    assert turn["speed_error_mps"] == pytest.approx(0.0, abs=1e-6)
    assert math.isnan(unfinished["yaw_rate_error_radps"])
