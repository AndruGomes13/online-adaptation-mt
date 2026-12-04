"""Strip geometry, the grounds' patches, the sand lattice mask and the divergence check."""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import numpy as np
import pytest
import torch
from isaaclab.sim import CuboidCfg
from isaaclab_newton.sim.spawners.mpm import MPMPointsCfg

import oamt.grounds
from oamt.grounds.base import add_container
from oamt.grounds.boards import BoardsCfg
from oamt.grounds.foam import FoamCfg
from oamt.grounds.gravel import GravelCfg
from oamt.grounds.patch import Patch
from oamt.grounds.sand import MPMSandCfg
from oamt.grounds.soil import MEMORY_FOAM, SoilCfg, bekker_sinkage, print_radius, settle
from oamt.grounds.water import WaterCfg
from oamt.sand.mpm import MAX_SAND_SPEED, sand_diverged, sand_spawner_cfg
from oamt.strip.layout import StripLayout
from oamt.strip.metrics import CrossingTracker
from oamt.strip.scene import GROUNDS, Ground, pit_z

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


def test_fall_height_is_measured_from_the_pit_floor() -> None:
    deep = StripLayout(pit_length=2.0, pit_width=1.2, pit_depth=0.3, ramp_length=0.3)
    speeds, timeouts = torch.tensor([0.5, 0.5]), torch.tensor([30.0, 30.0])
    standing_on_floor = torch.tensor(
        [[1.0, 0.0, 0.45 - 0.3], [-1.0, 0.0, 0.45]]
    )  # in the pit, on the runway
    kwargs = dict(
        lin_vel_b=torch.zeros(2, 3),
        gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 2),
        foot_pos=torch.zeros(2, 4, 3),
        power=torch.zeros(2),
    )
    tracker = CrossingTracker(deep, speeds, timeouts, 0.02, 50.0, pit_z=None)
    tracker.update(0.02, standing_on_floor, **kwargs)
    assert tracker.outcome.tolist() == [0, 0]  # upright on the pit floor is not a fall
    flush = CrossingTracker(deep, speeds, timeouts, 0.02, 50.0, pit_z=0.0)
    flush.update(0.02, standing_on_floor, **kwargs)
    assert flush.outcome.tolist() == [2, 0]  # on a flush pit that height is a fall


def test_snow_sinkage_carries_the_load_up_to_the_cap() -> None:
    cfg = SoilCfg(k=3.0e5, n=1.0, max_sink=0.07, foot_radius=0.03)
    r = cfg.foot_radius
    load = torch.tensor([0.0, 5.0, 50.0, 1.0e5])  # the 50 N sphere sinks past its radius
    z = bekker_sinkage(load, cfg)
    area = math.pi * torch.where(z < r, 2 * r * z - z**2, torch.full_like(z, r**2))
    torch.testing.assert_close((cfg.k * z * area)[:3], load[:3], rtol=1e-4, atol=1e-3)
    assert z[2] > r
    assert z[3] == pytest.approx(cfg.max_sink)


def test_boards_that_would_swing_through_the_pit_floor_are_rejected() -> None:
    shallow = StripLayout(pit_length=2.0, pit_width=1.0, pit_depth=0.05, ramp_length=0.0)
    with pytest.raises(ValueError, match="swing"):
        BoardsCfg().world_hook(shallow.pit)


def test_snow_print_is_the_foot_wide_once_sunk_past_its_radius() -> None:
    cfg = SoilCfg(foot_radius=0.03)
    sink = torch.tensor([0.0, 0.01, 0.03, 0.05, 0.07])
    radius = print_radius(sink, cfg)
    assert (radius.diff() >= 0).all()
    torch.testing.assert_close(radius[2:], torch.full((3,), 0.03))


def test_every_ground_has_a_material() -> None:
    assert set(get_args(Ground)) == set(GROUNDS)


def test_falls_count_from_what_the_robot_walks_on() -> None:
    dug, raised = StripLayout(pit_depth=0.2), StripLayout(pit_depth=0.2, elevated=True)
    for ground in ("pit", "water", "sand", "firm_sand"):
        assert pit_z(ground, dug) is None  # the dug floor
    for ground in ("flat", "foam", "ice", "gravel", "balance_boards", "snow", "mud", "seesaw"):
        assert pit_z(ground, dug) == 0.0
        assert pit_z(ground, raised) == (0.0 if ground == "flat" else 0.2)
    assert pit_z("water", raised) == 0.0  # the pool's floor is the runway


def test_patch_bounds_and_contains_follow_its_offset() -> None:
    patch = Patch(length=1.0, width=0.4, depth=0.1, x=2.0, y=-1.0)
    np.testing.assert_allclose(patch.bounds, ((2.0, -1.2, -0.1), (3.0, -0.8, 0.0)))
    assert patch.center == pytest.approx((2.5, -1.0))
    pos = torch.tensor([[2.5, -1.0, 0.0], [1.9, -1.0, 0.0], [2.5, -0.7, 0.0], [2.99, -1.19, 0.3]])
    assert patch.contains(pos).tolist() == [True, False, False, True]
    flat = patch.inside(np.array([[2.5, -1.0, -0.05], [2.5, -1.0, -0.15]]))
    assert flat.tolist() == [True, False]


@pytest.mark.parametrize("depth", [0.05, 0.085, 0.25])
def test_gravel_rests_on_the_floor_below_the_surface(depth: float) -> None:
    patch = Patch(length=1.0, width=0.6, depth=depth, x=0.5, y=0.2)
    gravel = GravelCfg(cover=0.5)
    stones = gravel.stones(patch, newton=True).values()
    cells = int(1.0 / (1.5 * 0.95 * gravel.stone)) * int(0.6 / (1.5 * 0.95 * gravel.stone))
    assert 0.3 * cells < len(stones) < 0.7 * cells
    for stone in stones:
        x, y, z = stone.init_state.pos
        assert isinstance(stone.spawn, CuboidCfg)
        height = stone.spawn.size[2]
        assert z - height / 2 == pytest.approx(-depth + 0.001)
        assert z + height / 2 <= 1e-9
        assert patch.contains(torch.tensor([x, y, 0.0])).item()


def test_gravel_needs_a_patch_deeper_than_a_stone() -> None:
    with pytest.raises(ValueError, match="shallower"):
        GravelCfg(stone=0.05).stones(Patch(1.0, 1.0, 0.04), newton=True)


def test_grounds_do_not_depend_on_the_strip() -> None:
    for module in Path(oamt.grounds.__file__).parent.glob("*.py"):
        assert "oamt.strip" not in module.read_text(), module.name


def test_a_raised_patch_moves_every_material_with_its_surface() -> None:
    import newton  # noqa: PLC0415

    patch = Patch(length=1.0, width=0.6, depth=0.3, x=0.5, y=0.2, z=0.3)
    np.testing.assert_allclose(patch.bounds, ((0.5, -0.1, 0.0), (1.5, 0.5, 0.3)))
    assert patch.inside(np.array([[1.0, 0.2, 0.01], [1.0, 0.2, -0.01]])).tolist() == [
        True,
        False,
    ]
    for stone in GravelCfg().stones(patch, newton=True).values():
        assert isinstance(stone.spawn, CuboidCfg)
        assert stone.init_state.pos[2] - stone.spawn.size[2] / 2 == pytest.approx(0.001)
    origin, identity = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    boards = newton.ModelBuilder()
    BoardsCfg().world_hook(patch)(boards, 0, origin, identity)
    top = BoardsCfg.thickness / 2
    np.testing.assert_allclose([np.asarray(q)[2] for q in boards.body_q], patch.z - top, atol=1e-6)
    soil = newton.ModelBuilder()
    SoilCfg().world_hook(patch)(soil, 0, origin, identity)
    assert np.asarray(soil.shape_transform[0])[2] == pytest.approx(patch.z - patch.depth)


def test_an_elevated_pit_stands_on_the_runways_with_sloped_edges() -> None:
    patch = StripLayout(pit_depth=0.2, ramp_length=0.3, elevated=True).pit
    assert (patch.z, patch.edge, patch.floor_z) == (0.2, 0.3, None)
    x = torch.tensor([0.0, 0.15, 0.3, 1.0, 1.85])
    torch.testing.assert_close(
        patch.surface_z(x, torch.zeros(5)), torch.tensor([0.0, 0.1, 0.2, 0.2, 0.1])
    )
    assert StripLayout(ramp_length=0.0).pit.floor_z is None  # straight walls: a flat-floored box


def test_grounds_refuse_profiles_they_cannot_follow() -> None:
    env_cfg = SimpleNamespace(scene=SimpleNamespace(), decimation=4)
    ramps, pile = LAYOUT.pit, Patch(1.0, 1.0, 0.1, z=0.1, edge=0.2)
    for ground in (FoamCfg(), GravelCfg(), BoardsCfg(), SoilCfg()):
        with pytest.raises(ValueError, match="flat floor"):
            ground.add(env_cfg, ramps, newton=True)
    for ground in (FoamCfg(), GravelCfg(), WaterCfg()):
        with pytest.raises(ValueError, match="edges"):
            ground.add(env_cfg, pile, newton=True)
    SoilCfg().add(env_cfg, pile, newton=True)
    WaterCfg().add(env_cfg, ramps, newton=True)


def test_a_container_lies_outside_its_patch() -> None:
    scene = SimpleNamespace()
    patch = Patch(1.0, 0.6, 0.2, x=0.5, y=0.1, z=0.3)
    add_container(SimpleNamespace(scene=scene), "Bed", patch, 0.01)
    (x0, y0, z0), (x1, y1, z1) = patch.bounds
    parts = vars(scene)
    assert sorted(parts) == [
        "Bed_floor",
        "Bed_wall_x0",
        "Bed_wall_x1",
        "Bed_wall_y0",
        "Bed_wall_y1",
    ]
    for box in parts.values():
        c, s = np.asarray(box.init_state.pos), np.asarray(box.spawn.size) / 2
        overlap = np.minimum(c + s, (x1, y1, z1)) - np.maximum(c - s, (x0, y0, z0))
        assert (overlap <= 1e-9).any()  # apart along some axis: no part reaches into the patch
        assert c[2] + s[2] <= z1 + 1e-9  # no part rises above the surface


def test_a_pile_gets_a_floor_but_no_walls() -> None:
    scene = SimpleNamespace()
    add_container(SimpleNamespace(scene=scene), "Pile", Patch(1.0, 1.0, 0.1, z=0.1, edge=0.3), 0.01)
    assert list(vars(scene)) == ["Pile_floor"]


def test_snow_keeps_its_prints_and_memory_foam_fills_them_back() -> None:
    rest, carve = torch.full((3,), 0.1), torch.tensor([0.07, torch.inf, torch.inf])
    printed = settle(rest, carve, rest, rise=0.0)
    torch.testing.assert_close(printed, torch.tensor([0.07, 0.1, 0.1]))
    lifted = torch.full((3,), torch.inf)
    torch.testing.assert_close(settle(printed, lifted, rest, rise=0.0), printed)  # plastic
    torch.testing.assert_close(
        settle(printed, lifted, rest, rise=0.01), torch.tensor([0.08, 0.1, 0.1])
    )
    torch.testing.assert_close(
        settle(printed, lifted, rest, rise=1.0), rest
    )  # back at rest, not above
    deeper = torch.tensor([0.05, torch.inf, torch.inf])
    torch.testing.assert_close(
        settle(printed, deeper, rest, rise=0.01)[0], torch.tensor(0.05)
    )  # sinks at once


def test_memory_foam_carries_a_standing_anymal_foot_below_its_cap() -> None:
    z = bekker_sinkage(torch.tensor([150.0]), MEMORY_FOAM).item()
    assert 0.02 < z < MEMORY_FOAM.max_sink
