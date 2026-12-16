"""The arena's paths: their geometry, turns, steering along them and the tracker's outcome and metrics."""

import math

import pytest
import torch

from oamt.arena.paths import (
    PATHS,
    SPACING,
    Outcome,
    PathSet,
    PathTracker,
    closest,
    episode_log,
    pursue,
)
from oamt.strip.env import heading_pi

SET = PathSet(list(PATHS.values()))
NAMES = list(PATHS)


def test_paths_are_resampled_evenly_to_their_length() -> None:
    square, circle = SET.length[NAMES.index("square_left")], SET.length[NAMES.index("circle_left")]
    assert square.item() == pytest.approx(12.6, abs=1e-3)
    # the circle's polygon is a little shorter than the circle
    assert circle.item() == pytest.approx(1.6 + 2 * math.pi * 1.6, abs=1e-2)
    for p in range(len(NAMES)):
        step = (SET.points[p, 1 : SET.last[p] + 1] - SET.points[p, : SET.last[p]]).norm(dim=1)
        assert step.min().item() == pytest.approx(SPACING, rel=0.05)
        assert step.max().item() == pytest.approx(SPACING, rel=0.05)


def _turn_at(name: str, s: float) -> bool:
    p = NAMES.index(name)
    return bool(SET.turn[p, (SET.s[p] - s).abs().argmin()])


def test_corners_and_arcs_are_turns_and_the_rest_straights() -> None:
    # the square's first corner is 1.4 m along it, the circle's lead-in ends at 1.6 m
    assert _turn_at("square_left", 1.4) and _turn_at("square_left", 1.0)
    assert not _turn_at("square_left", 0.5) and not _turn_at("square_left", 2.1)
    assert not _turn_at("circle_left", 0.8)
    assert _turn_at("circle_left", 5.0) and _turn_at("circle_left", 10.0)
    ends = SET.turn.gather(1, torch.stack([torch.zeros_like(SET.last), SET.last], dim=1))
    assert not ends.any()


def test_the_closest_point_does_not_jump_to_where_a_loop_ends() -> None:
    # the square ends at its first corner: standing there at the start, the closest point stays early on
    p = torch.tensor([NAMES.index("square_left")])
    index = closest(SET, p, torch.zeros(1, dtype=torch.long), torch.tensor([[1.4, 0.0]]))
    assert SET.s[p, index].item() == pytest.approx(1.0, abs=SPACING)  # SEARCH ahead, no further


def test_a_robot_sliding_back_along_its_path_is_not_off_it() -> None:
    p, no = torch.tensor([NAMES.index("circle_left")]), torch.zeros(1, dtype=torch.bool)
    tracker = PathTracker(SET, 1, dt=0.02, mass=50.0)
    tracker.start(torch.tensor([0]), p, torch.tensor([0.5]), torch.tensor([60.0]))
    index = torch.zeros(1, dtype=torch.long)
    out, back = torch.linspace(0.0, 0.8, 41), torch.linspace(0.8, 0.4, 21)
    for k, x in enumerate(torch.cat([out, back]).tolist()):
        pos = torch.tensor([[x, 0.03]])  # beside the straight lead-in
        index = closest(SET, p, index, pos)
        tracker.update(
            torch.tensor([k * 0.02]),
            index,
            pos,
            arrived=0.3,
            fell=no,
            left=no,
            diverged=no,
            lin_vel_error=torch.zeros(1),
            yaw_rate_error=torch.zeros(1),
            power=torch.zeros(1),
        )
    record = tracker.records()[0]
    assert record["cross_track_m"] == pytest.approx(0.03, abs=2e-3)
    assert record["cross_track_max_m"] == pytest.approx(0.03, abs=2e-3)
    assert record["progress"] == pytest.approx(0.8 / SET.length[p].item(), abs=1e-2)  # kept


def test_walking_sideways_aims_along_the_path_in_the_base_frame() -> None:
    # the path runs along +x; a robot that has turned 90 degrees left walks to its own right
    p = torch.tensor([NAMES.index("square_sideways")])
    velocity, error = pursue(
        SET,
        p,
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, 2),
        torch.tensor([math.pi / 2]),
        torch.tensor([0.5]),
        lookahead=0.5,
    )
    assert velocity[0].tolist() == pytest.approx([0.0, -0.5], abs=1e-5)
    assert error.item() == pytest.approx(-math.pi / 2)  # back to its start heading


def _follow(name: str, speed: float, bias: float, seconds: float = 60.0) -> PathTracker:
    """A robot that moves as commanded, plus its own turn `bias` [rad/s], along `name`."""
    p = torch.tensor([NAMES.index(name)])
    v = torch.tensor([speed])
    tracker = PathTracker(SET, 1, dt=0.02, mass=50.0)
    tracker.start(torch.tensor([0]), p, v, torch.tensor([seconds]))
    pos, heading = torch.zeros(1, 2), torch.zeros(1)
    index, integral = torch.zeros(1, dtype=torch.long), torch.zeros(1)
    t = torch.zeros(1)
    no = torch.zeros(1, dtype=torch.bool)
    while tracker.outcome[0] == Outcome.NONE:
        index = closest(SET, p, index, pos)
        tracker.update(
            t,
            index,
            pos,
            arrived=0.3,
            fell=no,
            left=no,
            diverged=no,
            lin_vel_error=torch.zeros(1),
            yaw_rate_error=torch.full((1,), bias),  # it turns by `rate + bias` for `rate`
            power=torch.full((1,), 100.0),
        )
        velocity, error = pursue(SET, p, index, pos, heading, v, lookahead=0.5)
        rate = heading_pi(error, integral, 0.02, 2.0, 0.5, (-1.0, 1.0), error.abs() < 0.2)
        c, s = torch.cos(heading), torch.sin(heading)
        pos += 0.02 * torch.stack(
            (c * velocity[:, 0] - s * velocity[:, 1], s * velocity[:, 0] + c * velocity[:, 1]),
            dim=1,
        )
        heading += 0.02 * (rate + bias)
        t += 0.02
    return tracker


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("speed", [0.5, 1.0])
def test_a_turning_robot_follows_every_path_to_its_end(name: str, speed: float) -> None:
    bias = -0.1
    (run,) = _follow(name, speed, bias).records()
    assert run["outcome"] == "done"
    record = {key: value for key, value in run.items() if isinstance(value, float)}
    assert record["progress"] > 0.95
    # the corners take time; the turns hold close to the path
    assert record["time_ratio"] < 1.6
    assert record["cross_track_m"] < 0.08
    assert record["turn_cross_track_m"] < 0.08
    assert record["cross_track_max_m"] < 0.2
    assert record["yaw_drift_radps"] == pytest.approx(bias, abs=1e-5)
    steps = record["outcome_time_s"] / 0.02 + 1
    energy = 100.0 * 0.02 * steps
    distance = record["progress"] * SET.length[NAMES.index(name)].item()
    assert record["cot"] == pytest.approx(energy / (50.0 * 9.81 * distance), rel=1e-3)


def test_a_robot_that_does_not_move_is_stuck_and_its_metrics_say_so() -> None:
    tracker = PathTracker(SET, 1, dt=0.02, mass=50.0)
    tracker.start(torch.tensor([0]), torch.tensor([0]), torch.tensor([0.5]), torch.tensor([1.0]))
    no = torch.zeros(1, dtype=torch.bool)
    for k in range(60):
        tracker.update(
            torch.tensor([k * 0.02]),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, 2),
            arrived=0.3,
            fell=no,
            left=no,
            diverged=no,
            lin_vel_error=torch.full((1,), 0.5),
            yaw_rate_error=torch.zeros(1),
            power=torch.zeros(1),
        )
    record = tracker.records()[0]
    assert record["outcome"] == "stuck"
    assert record["outcome_time_s"] == pytest.approx(1.0)
    assert record["progress"] == 0.0
    assert math.isnan(record["time_ratio"]) and math.isnan(record["cot"])
    assert record["lin_vel_error_mps"] == pytest.approx(0.5)
    log = episode_log([record])
    assert log["Path/stuck"] == 1.0 and log["Path/done"] == 0.0
    assert log["Path/square_left/done"] == 0.0 and math.isnan(log["Path/square_left/time_ratio"])


def test_a_diverged_step_ends_the_run_and_leaves_its_metrics_as_they_were() -> None:
    tracker = PathTracker(SET, 1, dt=0.02, mass=50.0)
    tracker.start(torch.tensor([0]), torch.tensor([0]), torch.tensor([0.5]), torch.tensor([10.0]))
    no = torch.zeros(1, dtype=torch.bool)

    def step(k: int, pos: torch.Tensor, diverged: torch.Tensor, value: float) -> None:
        error = torch.full((1,), value)
        tracker.update(
            torch.tensor([k * 0.02]),
            torch.tensor([k]),
            pos,
            arrived=0.3,
            fell=no,
            left=no,
            diverged=diverged,
            lin_vel_error=error,
            yaw_rate_error=error,
            power=error,
        )

    for k in range(1, 6):
        step(k, SET.points[0, k][None] + torch.tensor([0.0, 0.05]), no, 0.1)
    before = tracker.records()[0]
    step(6, torch.full((1, 2), math.nan), ~no, math.nan)
    after = tracker.records()[0]
    assert after["outcome"] == "diverged"
    kept = [k for k, v in before.items() if isinstance(v, float) and not math.isnan(v)]
    assert "cross_track_m" in kept and "lin_vel_error_mps" in kept
    assert all(after[k] == pytest.approx(before[k]) for k in kept if k != "outcome_time_s")
