"""The arena's command profiles: their geometry, segment lookup, and the tracker's metrics."""

import math

import pytest
import torch

from oamt.arena.env import ArenaCfg
from oamt.arena.profiles import (
    PROFILES,
    Outcome,
    ProfileSet,
    ProfileTracker,
    episode_log,
    extent,
    segment_means,
)

NAMES = list(PROFILES)
SET = ProfileSet(list(PROFILES.values()))


@pytest.mark.parametrize("name", NAMES)
def test_profiles_tracked_exactly_stay_in_the_arena(name: str) -> None:
    arena = ArenaCfg()
    assert extent(PROFILES[name]) <= arena.size / 2 - arena.margin + 0.01


def test_a_full_circle_comes_back_to_its_start() -> None:
    (_, arc) = PROFILES["circle_left_slow"].segments
    assert arc.duration * arc.command[2] == pytest.approx(2 * math.pi)


def test_each_time_falls_in_its_segment_and_the_last_one_holds() -> None:
    p = torch.tensor([NAMES.index("turn")] * 4)
    # the turn profile: 1 s standing, then 4 s segments
    t = torch.tensor([0.0, 0.99, 1.0, 100.0])
    assert SET.segment(p, t).tolist() == [0, 0, 1, 4]
    assert SET.command[p[0], 1].tolist() == [0.0, 0.0, 0.5]


def _run(name: str, gain: float, lag: float, dt: float = 0.02) -> dict[str, object]:
    """A robot whose velocity follows `gain` times the command with a first-order `lag` [s]."""
    p = torch.tensor([NAMES.index(name)])
    tracker = ProfileTracker(SET, 1, dt)
    tracker.start(torch.tensor([0]), p)
    velocity, t = torch.zeros(1, 3), torch.zeros(1)
    no = torch.zeros(1, dtype=torch.bool)
    while tracker.outcome[0] == Outcome.NONE:
        command = SET.command[p, SET.segment(p, t)]
        velocity += dt / lag * (gain * command - velocity)
        t += dt
        tracker.update(t, velocity, fell=no, left=no, diverged=no)
    return tracker.records()[0]


def _segments(record: dict[str, object]) -> dict[str, dict[str, float]]:
    return segment_means([record])


def test_a_robot_that_turns_short_shows_a_signed_yaw_error_and_a_quick_one_responds_sooner() -> (
    None
):
    exact = _segments(_run("turn", gain=1.0, lag=0.1))
    short = _segments(_run("turn", gain=0.8, lag=0.1))
    slow = _segments(_run("turn", gain=1.0, lag=0.4))
    assert exact["turn_+1"]["yaw_rate_error_radps"] == pytest.approx(0.0, abs=1e-3)
    assert short["turn_+1"]["yaw_rate_error_radps"] == pytest.approx(-0.2, abs=1e-3)
    assert short["turn_-1"]["yaw_rate_error_radps"] == pytest.approx(0.2, abs=1e-3)
    assert exact["turn_+1"]["speed_error_mps"] == pytest.approx(0.0, abs=1e-6)
    # the smoothed velocity reaches 80% of a step: a few lags
    assert 0.1 < exact["turn_+0.5"]["response_s"] < slow["turn_+0.5"]["response_s"] < 2.0
    # a robot at 80% never comes within 20% of the step from 0.5 to 1 rad/s: the segment's 4 s
    assert short["turn_+1"]["response_s"] == pytest.approx(4.0)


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
