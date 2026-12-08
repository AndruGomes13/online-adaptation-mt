"""The course: its layout, the grounds it accepts, and its falls."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oamt.course.env import CourseCfg, CourseEnvCfg, diverged, episode_log, fell
from oamt.strip.layout import PITS


def _top(box):  # noqa: ANN001, ANN202
    """(x0, x1, top z) of an unturned box."""
    return (
        box.center[0] - box.size[0] / 2,
        box.center[0] + box.size[0] / 2,
        box.center[2] + box.size[2] / 2,
    )


def test_a_course_lays_its_pits_end_to_end_with_solid_ground_between() -> None:
    course = CourseCfg(grounds=["foam", "water", "snow"], pit_length=2.0, gap=1.0)
    boxes = {box.name: box for box in course.boxes()}
    assert len(boxes) == len(course.boxes())  # unique names
    # approach | foam | gap_0 | water | gap_1 | snow | exit, each solid piece flush with the runway
    for name, (x0, x1) in {
        "approach": (-course.approach_length, 0.0),
        "gap_0": (2.0, 3.0),
        "gap_1": (5.0, 6.0),
        "exit": (8.0, 9.5),
    }.items():
        assert _top(boxes[name]) == pytest.approx((x0, x1, 0.0)), name
    for i, ground in enumerate(course.grounds):
        patch = course.patch(i)
        assert (patch.name, patch.x, patch.length) == (ground, 3.0 * i, 2.0)
        assert _top(boxes[f"{ground}_pit_floor"])[2] == pytest.approx(-PITS[ground][0])
    water = course.patch(1)
    assert water.floor_z is not None  # its ramps, moved to the pit
    np.testing.assert_allclose(
        water.floor_z(np.array([3.0, 4.0, 5.0]), np.zeros(3)), [0.0, -0.2, 0.0]
    )
    assert course.patch(0).floor_z is None and course.patch(2).floor_z is None


@pytest.mark.parametrize(
    ("grounds", "match"),
    [
        (["foam", "sand"], "no course pit"),
        (["ice", "ice"], "each ground once"),
        ([], "at least one ground"),
        ("[foam,ice]", "quote it"),
    ],
)
def test_the_course_env_refuses_bad_grounds_before_building(grounds: list[str], match: str) -> None:
    from oamt.course.course_env import CourseEnv  # noqa: PLC0415  # loads the env classes

    cfg = CourseEnvCfg()
    cfg.course.grounds = grounds
    with pytest.raises(ValueError, match=match):
        CourseEnv(cfg)


@pytest.mark.parametrize("ground", list(PITS))
def test_every_course_pit_fits_its_ground(ground: str) -> None:
    from oamt.strip.scene import GROUNDS  # noqa: PLC0415

    cfg = CourseEnvCfg()
    presets = cfg.sim.physics  # gravel runs on PhysX only
    cfg.sim.physics = presets.ovphysx if ground == "gravel" else presets.newton_mjwarp  # ty: ignore[missing-attribute]
    GROUNDS[ground].add(cfg, CourseCfg(grounds=[ground]).patch(0))  # runs the ground's own checks


class _Scene(dict[str, object]):
    env_origins = torch.zeros(7, 3)


def test_a_fall_is_a_tilt_or_a_low_base_over_what_the_robot_walks_on() -> None:
    course = CourseCfg(grounds=["foam", "water"])
    water = course.pit_x(1) + course.pit_length / 2
    # on the approach, low there, in the water (floor 0.2 m down), low there, tilted, blown up, low on its ramp
    pos = torch.tensor(
        [
            [-1.0, 0, 0.5],
            [-1.0, 0, 0.2],
            [water, 0, 0.2],
            [water, 0, 0.0],
            [-1.0, 0, 0.5],
            [math.nan, 0, 0.5],
            [course.pit_x(1) + 0.3, 0, 0.15],  # the ramp's floor 0.1 m down
        ]
    )
    gravity = torch.tensor([[0.0, 0, -1]] * 7)
    gravity[4] = torch.tensor([0.0, -1, 0])
    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=pos), projected_gravity_b=SimpleNamespace(torch=gravity)
    )
    env = SimpleNamespace(
        cfg=SimpleNamespace(course=course), scene=_Scene(robot=SimpleNamespace(data=data))
    )
    assert fell(env).tolist() == [False, True, False, True, True, False, True]
    assert diverged(env).tolist() == [False] * 5 + [True, False]


def test_episode_log_shares_outcomes_and_averages_progress() -> None:
    records = [
        {"outcome": "done", "progress_m": 17.0, "pits_cleared": 6},
        {"outcome": "fell", "progress_m": 4.0, "pits_cleared": 1},
        {"outcome": "time_out", "progress_m": 13.0, "pits_cleared": 4},
        {"outcome": "fell", "progress_m": 2.0, "pits_cleared": 0},
    ]
    log = episode_log(records)
    assert log == pytest.approx(
        {
            "Course/diverged": 0.0,
            "Course/fell": 0.5,
            "Course/done": 0.25,
            "Course/time_out": 0.25,
            "Course/progress_m": 9.0,
            "Course/pits_cleared": 2.75,
        }
    )
