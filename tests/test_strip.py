"""The strip: its geometry, sand lattice mask, divergence check, crossing tracker and grounds."""

import math
import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import cast, get_args

import numpy as np
import pytest
import torch
from isaaclab_newton.sim.spawners.mpm import MPMPointsCfg

from oamt.grounds.sand import MPMSandCfg
from oamt.sand.mpm import MAX_SAND_SPEED, sand_diverged, sand_spawner_cfg
from oamt.strip.layout import StripLayout
from oamt.strip.metrics import CURVE, CrossingTracker
from oamt.strip.scene import GROUNDS, Ground, add_strip, pit_z

LAYOUT = StripLayout(
    pit_length=2.0, pit_width=1.2, pit_depth=0.1, ramp_length=0.3, side_ramp_length=0.2
)
RAMPS = {"ramp_entry", "ramp_exit", "ramp_left", "ramp_right"}


def _corners(box):  # noqa: ANN001, ANN202
    lower = tuple(c - s / 2 for c, s in zip(box.center, box.size, strict=True))
    upper = tuple(c + s / 2 for c, s in zip(box.center, box.size, strict=True))
    return lower, upper


def _sorted_rows(a) -> np.ndarray:  # noqa: ANN001
    return np.asarray(sorted(np.round(a, 12).tolist()))


@pytest.mark.parametrize("sunken", [True, False])
def test_boxes_tile_the_strip_without_gaps(sunken: bool) -> None:
    b = {box.name: _corners(box) for box in LAYOUT.boxes(sunken) if box.name not in RAMPS}
    end = LAYOUT.ramp_length if sunken else 0.0
    side = LAYOUT.side_ramp_length if sunken else 0.0
    half = LAYOUT.pit_width / 2
    assert b["approach"][1][0] == pytest.approx(0.0, abs=1e-12)
    assert b["exit"][0][0] == pytest.approx(LAYOUT.pit_length)
    assert b["wall_left"][0][1] == pytest.approx(half)
    np.testing.assert_allclose(b["pit_floor"][0][:2], (end, -half + side), atol=1e-12)
    np.testing.assert_allclose(
        b["pit_floor"][1][:2], (LAYOUT.pit_length - end, half - side), atol=1e-12
    )
    assert b["pit_floor"][1][2] == pytest.approx(-LAYOUT.pit_depth if sunken else 0.0, abs=1e-12)


def test_ramps_join_the_runway_level_to_the_pit_floor() -> None:
    b = {box.name: box for box in LAYOUT.boxes(sunken=True)}
    x1, r, s, d, h = (
        LAYOUT.pit_length,
        LAYOUT.ramp_length,
        LAYOUT.side_ramp_length,
        LAYOUT.pit_depth,
        0.6,
    )
    expected = {
        "ramp_entry": [(0, -h, 0), (0, h, 0), (r, -h, -d), (r, h, -d)],
        "ramp_exit": [(x1 - r, -h, -d), (x1 - r, h, -d), (x1, -h, 0), (x1, h, 0)],
        "ramp_right": [(0, -h, 0), (x1, -h, 0), (0, -h + s, -d), (x1, -h + s, -d)],
        "ramp_left": [(0, h - s, -d), (x1, h - s, -d), (0, h, 0), (x1, h, 0)],
    }
    for name, want in expected.items():
        np.testing.assert_allclose(
            _sorted_rows(b[name].top_corners()), _sorted_rows(want), atol=1e-12, err_msg=name
        )
    # the quaternion agrees with the matrix: both must give the same upward normal of the top face
    entry = b["ramp_entry"]
    x, y, z, w = entry.quat_xyzw
    normal_quat = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    top = entry.top_corners()
    normal_box = np.cross(top[1] - top[0], top[2] - top[0])
    normal_box /= np.linalg.norm(normal_box) * np.sign(normal_box[2])
    np.testing.assert_allclose(normal_box, normal_quat, atol=1e-12)
    assert normal_quat[0] > 0.0  # the entry ramp leans forward, its normal tilts towards +x


def test_floor_slopes_down_to_the_pit_depth() -> None:
    x = np.array([0.0, 0.15, 0.3, 1.0, 1.85, 2.0])
    np.testing.assert_allclose(LAYOUT.floor_z(x, 0.0), [0.0, -0.05, -0.1, -0.1, -0.05, 0.0])
    y = np.array([-0.6, -0.5, -0.4, 0.0, 0.5, 0.6])
    np.testing.assert_allclose(LAYOUT.floor_z(1.0, y), [0.0, -0.05, -0.1, -0.1, -0.05, 0.0])
    # in a corner the shallower ramp wins
    assert LAYOUT.floor_z(0.15, 0.55) == pytest.approx(-0.025)
    np.testing.assert_allclose(StripLayout(ramp_length=0.0).floor_z(x, 0.6), -0.1)


@pytest.mark.parametrize(
    "kwargs",
    [{"pit_depth": 0.0}, {"pit_length": -1.0}, {"ramp_length": 1.0}, {"side_ramp_length": 0.6}],
)
def test_invalid_layouts_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        StripLayout(**kwargs)


def test_sand_spawner_drops_particles_below_the_ramps() -> None:
    sand = MPMSandCfg(voxel_size=0.05).block(LAYOUT.pit)
    grid, points = sand_spawner_cfg(sand), sand_spawner_cfg(sand, LAYOUT.pit.inside)
    assert isinstance(points, MPMPointsCfg)
    positions = np.asarray(points.positions)
    assert LAYOUT.pit.inside(positions).all()
    # kept fraction of the block = mean sand depth / pit depth
    x, y = np.meshgrid(np.linspace(0.0, 2.0, 401), np.linspace(-0.6, 0.6, 241))
    fraction = -LAYOUT.floor_z(x, y).mean() / LAYOUT.pit_depth
    full = math.prod(
        math.ceil(2 * e / sand.voxel_size) for e in np.subtract(sand.upper, sand.lower)
    )
    assert len(positions) / full == pytest.approx(fraction, abs=0.02)
    assert points.material == grid.material
    assert points.radius == pytest.approx(sand.particle_spacing / 2)


def test_sand_diverged_flags_fast_and_non_finite_particles_per_env() -> None:
    pos = torch.zeros(4, 10, 3)
    vel = torch.zeros(4, 10, 3)
    vel[1, 3, 0] = MAX_SAND_SPEED + 1.0
    pos[2, 5, 1] = float("nan")
    vel[3, 7, 2] = float("inf")
    assert sand_diverged(pos, vel).tolist() == [False, True, True, True]
    pos[0, 0] = 100.0  # far but slow sand (kicked out of the pit) is fine
    assert not sand_diverged(pos, vel)[0]


def _tracker(
    layout: StripLayout, pit_z: float | None, n: int = 2, pit_edge: float = 0.0
) -> CrossingTracker:
    tracker = CrossingTracker(layout, n, 0.02, 50.0, pit_z=pit_z, pit_edge=pit_edge)
    tracker.start(torch.arange(n), torch.full((n,), 0.5), torch.full((n,), 30.0))
    return tracker


def _step(pos: torch.Tensor) -> dict[str, torch.Tensor]:
    n = len(pos)
    return dict(
        pos=pos,
        lin_vel_b=torch.zeros(n, 3),
        ang_vel_b=torch.zeros(n, 3),
        gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
        foot_pos=torch.zeros(n, 4, 3),
        power=torch.zeros(n),
    )


def test_fall_height_is_measured_from_the_pit_floor() -> None:
    deep = StripLayout(pit_length=2.0, pit_width=1.2, pit_depth=0.3, ramp_length=0.3)
    # in the pit, on the runway
    standing_on_floor = _step(torch.tensor([[1.0, 0.0, 0.45 - 0.3], [-1.0, 0.0, 0.45]]))
    t = torch.full((2,), 0.02)
    tracker = _tracker(deep, pit_z=None)
    tracker.update(t, **standing_on_floor)
    assert tracker.outcome.tolist() == [0, 0]  # upright on the pit floor is not a fall
    flush = _tracker(deep, pit_z=0.0)
    flush.update(t, **standing_on_floor)
    assert flush.outcome.tolist() == [2, 0]  # on a flush pit that height is a fall


def test_walking_down_a_piles_slope_is_not_a_fall() -> None:
    pile = StripLayout(pit_length=2.0, pit_depth=0.15, elevated=True)
    # base 0.35 m up, 0.1 m before the pile's end: 0.31 m above its slope, 0.2 m below its top
    walking_down = _step(torch.tensor([[1.9, 0.0, 0.35]]))
    sloped = _tracker(pile, pit_z=0.15, n=1, pit_edge=0.4)
    sloped.update(torch.full((1,), 0.02), **walking_down)
    assert sloped.outcome.tolist() == [0]
    flat_topped = _tracker(pile, pit_z=0.15, n=1)
    flat_topped.update(torch.full((1,), 0.02), **walking_down)
    assert flat_topped.outcome.tolist() == [2]


def test_a_restarted_crossing_starts_afresh_and_leaves_the_others() -> None:
    tracker = _tracker(LAYOUT, pit_z=None)
    with torch.inference_mode():  # a rollout; the restart below is a reset outside it
        tracker.update(
            torch.full((2,), 1.0), **_step(torch.tensor([[5.0, 0.0, 0.45], [1.0, 0.0, 0.45]]))
        )
    tracker.start(torch.tensor([0]), torch.tensor([1.0]), torch.tensor([2.0]))
    restarted, ongoing = tracker.records()
    fresh = {**_tracker(LAYOUT, pit_z=None, n=1).records()[0], "speed": 1.0}
    assert restarted.pop(CURVE) == pytest.approx(fresh.pop(CURVE), nan_ok=True)
    assert restarted == pytest.approx(fresh, nan_ok=True)  # every field back to its start
    assert ongoing["pit_progress_m"] == pytest.approx(1.0)  # untouched
    tracker.update(
        torch.tensor([2.0, 2.0]), **_step(torch.tensor([[-1.0, 0.0, 0.45], [1.0, 0.0, 0.45]]))
    )
    # its own 2 s timeout
    assert [r["outcome"] for r in tracker.records(torch.tensor([0]))] == ["stuck"]


def test_entry_steady_state_and_curve_split_a_long_crossing_by_distance() -> None:
    # water's long pit: the steady state runs from 2.6 m to 6.65 m
    layout = StripLayout(pit_length=8.0, pit_width=2.0, pit_depth=0.2, ramp_length=0.6)
    tracker = CrossingTracker(layout, 1, 0.02, 50.0)
    tracker.start(torch.tensor([0]), torch.tensor([1.0]), torch.tensor([30.0]))
    # 5 mm off the grid, so no step lands on a window or bin edge
    for i, x in enumerate(torch.arange(-1.505, 8.6, 0.02).tolist()):
        step = _step(torch.tensor([[x, 0.0, 0.45]]))
        # 0.5 m/s in the entry, then 0.8 m/s; 0.1 m/s sideways throughout
        step["lin_vel_b"] = torch.tensor([[0.5 if x < 2.6 else 0.8, 0.1, 0.0]])
        tracker.update(torch.full((1,), 0.02 * (i + 1)), **step)
    (record,) = tracker.records()
    assert record["outcome"] == "crossed"
    assert record["entry_speed_error_mps"] == pytest.approx(0.5, abs=1e-5)
    assert record["steady_reached"] == 1.0
    assert record["steady_speed_mps"] == pytest.approx(0.8, abs=1e-5)
    assert record["steady_speed_error_mps"] == pytest.approx(0.2, abs=1e-5)
    assert record["steady_lateral_speed_mps"] == pytest.approx(0.1, abs=1e-5)
    curve, x = cast(list[float], record[CURVE]), tracker.curve_x.tolist()
    assert len(curve) == 36
    assert curve[x.index(2.0)] == pytest.approx(0.5, abs=1e-5)
    assert curve[x.index(7.75)] == pytest.approx(0.2, abs=1e-5)
    short = _tracker(LAYOUT, pit_z=None, n=1)
    short.update(torch.full((1,), 0.02), **_step(torch.tensor([[1.0, 0.0, 0.45]])))
    assert math.isnan(cast(float, short.records()[0]["steady_reached"]))  # no steady state on 2 m


def test_a_training_task_on_the_strip_keeps_its_policy_and_takes_the_strip() -> None:
    from isaaclab.utils import to_dict  # noqa: PLC0415
    from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: PLC0415

    import oamt.tasks  # noqa: F401, PLC0415  # registers the tasks
    from oamt.strip.env import StripEnvCfg, strip_task  # noqa: PLC0415

    assert strip_task("Oamt-Strip-AnymalD") == "Oamt-Strip-AnymalD"
    task = "Oamt-Velocity-Flat-AnymalD"
    cfg = cast(StripEnvCfg, load_cfg_from_registry(strip_task(task), "env_cfg_entry_point"))
    trained = cast(StripEnvCfg, load_cfg_from_registry(task, "env_cfg_entry_point"))
    assert to_dict(cfg.observations.policy) == to_dict(trained.observations.policy)
    assert cfg.strip.ground == "flat" and cfg.scene.terrain is None
    flat = load_cfg_from_registry(strip_task("Oamt-Bench-Flat-AnymalD"), "env_cfg_entry_point")
    assert to_dict(flat) == to_dict(
        load_cfg_from_registry("Oamt-Strip-AnymalD", "env_cfg_entry_point")
    )


def test_play_mode_works_on_the_strip_and_course() -> None:
    from oamt.course.env import CourseEnvCfg, G1CourseEnvCfg  # noqa: PLC0415
    from oamt.strip.env import G1StripEnvCfg, StripEnvCfg  # noqa: PLC0415

    for cfg in (StripEnvCfg(), CourseEnvCfg(), G1StripEnvCfg(), G1CourseEnvCfg()):
        cfg.play_mode()
        assert cfg.scene.num_envs <= 50
        assert not cfg.observations.policy.enable_corruption


def test_the_g1_walks_on_its_soles_with_only_the_walk_terminations() -> None:
    from oamt.course.env import G1CourseEnvCfg  # noqa: PLC0415
    from oamt.strip.env import G1StripEnvCfg  # noqa: PLC0415
    from oamt.tasks.g1.bench import FOOT  # noqa: PLC0415

    for cfg in (G1StripEnvCfg(), G1CourseEnvCfg()):
        assert cfg.foot == FOOT
        # G1RoughEnvCfg retargets `base_contact`; the contact sensor it reads is gone
        assert cfg.terminations.base_contact is None and cfg.scene.contact_forces is None


def test_dug_sand_adds_no_rigid_body_to_the_strip() -> None:  # the benchmark suite's scene
    from isaaclab.assets import RigidObjectCfg  # noqa: PLC0415

    from oamt.strip.env import StripEnvCfg  # noqa: PLC0415

    cfg, layout = StripEnvCfg(), StripLayout(pit_depth=0.2)
    cfg.sim.physics = cfg.sim.physics.newton_mjwarp  # ty: ignore[missing-attribute]  # the preset resolved
    add_strip(cfg, layout, "firm_sand")
    rigid = {name for name, c in vars(cfg.scene).items() if isinstance(c, RigidObjectCfg)}
    assert rigid == {f"ground_{box.name}" for box in layout.boxes(sunken=True)}


def test_a_raised_ground_gets_walls_on_the_runways_and_a_pile_must_be_raised() -> None:
    from isaaclab.assets import RigidObjectCfg  # noqa: PLC0415

    from oamt.strip.env import StripEnvCfg  # noqa: PLC0415

    def rigid(ground: Ground, layout: StripLayout) -> set[str]:
        cfg = StripEnvCfg()
        cfg.sim.physics = cfg.sim.physics.newton_mjwarp  # ty: ignore[missing-attribute]  # the preset resolved
        add_strip(cfg, layout, ground)
        return {name for name, c in vars(cfg.scene).items() if isinstance(c, RigidObjectCfg)}

    raised = StripLayout(pit_depth=0.2, elevated=True)
    boxes = {f"ground_{box.name}" for box in raised.boxes(sunken=False)}
    for ground, prim in (("firm_sand", "pit_box"), ("snow", "pit_soil")):
        walls = {f"{prim}_wall_{side}" for side in ("x0", "x1", "y0", "y1")}
        assert rigid(ground, raised) == boxes | walls
    assert rigid("sand_pile", raised) == boxes  # its sides slope down to the runways
    with pytest.raises(ValueError, match="pile"):
        rigid("sand_pile", StripLayout(pit_depth=0.2))
    with pytest.raises(ValueError, match="elevated"):
        rigid("flat", raised)


def test_every_ground_name_has_a_ground() -> None:
    assert set(get_args(Ground)) == set(GROUNDS)


def test_falls_count_from_what_the_robot_walks_on() -> None:
    dug, raised = StripLayout(pit_depth=0.2), StripLayout(pit_depth=0.2, elevated=True)
    for ground in ("pit", "water", "gravel", "sand", "firm_sand"):
        assert pit_z(ground, dug) is None  # the dug floor
    for ground in ("flat", "foam", "ice", "snow", "mud", "memory_foam"):
        assert pit_z(ground, dug) == 0.0
        assert pit_z(ground, raised) == (0.0 if ground == "flat" else 0.2)
    assert pit_z("water", raised) == pit_z("gravel", raised) == 0.0  # their floor is the runway


@pytest.mark.parametrize("ground", ["gravel", "water"])
def test_a_material_task_is_its_material_suite_condition(ground: str) -> None:
    from isaaclab.utils import to_dict  # noqa: PLC0415
    from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415

    from oamt.strip.env import strip_task  # noqa: PLC0415
    from oamt.tasks import material_task  # noqa: PLC0415

    task = material_task(ground)
    assert strip_task(task) == task
    experiment = Path(__file__).parents[1] / "experiments/material_suite.py"
    condition = runpy.run_path(str(experiment))["CONDITIONS"][ground]
    overrides = [f"env.strip.{field}={value}" for field, value in condition.strip.items()]
    suite, _ = resolve_task_config(
        "Oamt-Strip-AnymalD", None, overrides=[f"physics={condition.physics}", *overrides]
    )
    named, _ = resolve_task_config(task, None, overrides=[])
    assert to_dict(named) == to_dict(suite)


def _strip_command(pos: torch.Tensor, yaw: torch.Tensor, origin: torch.Tensor, **gains: float):  # noqa: ANN202
    """The strip's velocity command alone, on a robot at `pos` heading `yaw`: no env or simulator."""
    from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg  # noqa: PLC0415

    from oamt.strip.env import StripVelocityCommand, StripVelocityCommandCfg  # noqa: PLC0415

    command = object.__new__(StripVelocityCommand)
    command.cfg = StripVelocityCommandCfg(
        heading_command=True,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0), heading=(0.0, 0.0)
        ),
        **gains,
    )
    # stand-ins for the env and the robot with what the command reads
    scene = SimpleNamespace(env_origins=origin)
    command._env = SimpleNamespace(step_dt=0.02, scene=scene)  # ty: ignore[invalid-assignment]
    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=pos), heading_w=SimpleNamespace(torch=yaw)
    )
    command.robot = SimpleNamespace(data=data)  # ty: ignore[invalid-assignment]
    n = len(pos)
    command.speeds = torch.ones(n)
    command.vel_command_b, command.heading_target = torch.zeros(n, 3), torch.zeros(n)
    command.heading_integral = torch.zeros(n)
    command.is_heading_env = torch.zeros(n, dtype=torch.bool)
    command.is_standing_env = torch.zeros(n, dtype=torch.bool)
    command._resample_command(torch.arange(n))
    return command


def _walk_straight(bias: float, y0: float, **gains: float) -> tuple[float, float, float]:
    """A unicycle at 1 m/s turning at `bias` [rad/s] besides the command's yaw rate, from `y0` [m], for 30 s.

    Returns its heading [rad], sideways offset [m] and heading integral at the end.
    """
    origin = torch.tensor([[3.0, -7.0, 0.0]])  # an env origin off the world's axes
    pos, yaw = origin + torch.tensor([[0.0, y0, 0.0]]), torch.zeros(1)
    command = _strip_command(pos, yaw, origin, **gains)
    dt = 0.02  # the command's step
    for _ in range(int(30.0 / dt)):
        command._update_command()  # noqa: SLF001  # as the command manager does each env step
        yaw += (command.vel_command_b[:, 2] + bias) * dt
        pos[:, 0] += torch.cos(yaw) * dt
        pos[:, 1] += torch.sin(yaw) * dt
    return yaw.item(), (pos - origin)[0, 1].item(), command.heading_integral.item()


def test_the_strip_command_steers_a_turning_policy_back_to_the_centreline() -> None:
    bias, kp = -0.1, 0.5  # [rad/s] the policy's own turn; the velocity tasks' heading stiffness
    # Isaac Lab's proportional loop: a steady heading error of bias / stiffness, and the robot walks off sideways
    yaw, y, _ = _walk_straight(bias, 0.0, heading_control_stiffness=kp)
    assert yaw == pytest.approx(bias / kp, abs=1e-3)
    assert y < -3.0
    # the integral takes back the heading error, not the offset (speed * bias / gain) it left
    yaw, y, _ = _walk_straight(bias, 0.0, heading_control_stiffness=kp, heading_integral_gain=0.5)
    assert yaw == pytest.approx(0.0, abs=1e-3)
    assert y == pytest.approx(bias / 0.5, abs=1e-2)
    # pure pursuit with it takes back both, from either side
    for y0 in (0.3, -0.3):
        yaw, y, integral = _walk_straight(
            bias, y0, lookahead=1.0, heading_control_stiffness=1.0, heading_integral_gain=0.5
        )
        assert yaw == pytest.approx(0.0, abs=1e-3)
        assert y == pytest.approx(0.0, abs=1e-3)
        assert integral * 0.5 == pytest.approx(-bias, abs=1e-3)  # it holds the policy's turn


def test_the_heading_integral_stops_at_the_yaw_rate_limit_and_resets() -> None:
    origin = torch.zeros(1, 3)
    # a robot that does not turn, 1 rad off its heading target, for 10 s
    command = _strip_command(origin.clone(), torch.ones(1), origin, heading_integral_gain=0.5)
    for _ in range(500):
        command._update_command()  # noqa: SLF001
    assert command.heading_integral.item() * 0.5 == pytest.approx(-1.0)
    assert command.vel_command_b[0, 2].item() == pytest.approx(-1.0)
    command._resample_command(torch.tensor([0]))  # noqa: SLF001  # as a reset does
    assert command.heading_integral.item() == 0.0
