"""The grounds: soil sinkage and prints, gravel and slabs and walls on their patch, the patch profiles."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab.sim import CuboidCfg

import oamt.grounds
from oamt.grounds.base import GroundCfg, add_walls, immovable_apart
from oamt.grounds.foam import FoamCfg
from oamt.grounds.gravel import GravelCfg
from oamt.grounds.ice import IceCfg
from oamt.grounds.patch import Patch
from oamt.grounds.sand import SAND_PILE
from oamt.grounds.soil import MEMORY_FOAM, MUD_PILE, SNOW, SNOW_PILE, SoilCfg, carve, rise
from oamt.grounds.water import WaterCfg
from oamt.strip.layout import StripLayout

LAYOUT = StripLayout(
    pit_length=2.0, pit_width=1.2, pit_depth=0.1, ramp_length=0.3, side_ramp_length=0.2
)


BED = Patch(length=0.4, width=0.4, depth=0.1)  # the foot stands at its middle, (0.2, 0)


def press(
    cfg: SoilCfg, load: float, heights: np.ndarray | None = None, rise_by: float = 0.0
) -> np.ndarray:
    """Heights [m] over the base of a soil bed at rest (or at `heights`) after a step under one foot."""
    nrow, ncol = cfg.grid(BED)
    (x0, y0, _), (x1, y1, _) = BED.bounds
    start = np.full(nrow * ncol, BED.depth) if heights is None else heights.flatten()
    elevations = wp.array(start / BED.depth, dtype=float, device="cpu")
    offsets = wp.zeros(1, dtype=wp.int32, device="cpu")
    rest = wp.ones(nrow * ncol, dtype=float, device="cpu")
    wp.launch(
        rise,
        dim=(1, nrow * ncol),
        inputs=[elevations, offsets, rest, rise_by / BED.depth],
        device="cpu",
    )
    grid = (x0, y0, (x1 - x0) / (ncol - 1), (y1 - y0) / (nrow - 1), nrow, ncol)
    feet = wp.array([[wp.vec3(0.2, 0.0, 0.0)]], dtype=wp.vec3, device="cpu")
    inputs = [
        wp.array([[load]], dtype=float, device="cpu"),
        wp.array([[BED.depth]], dtype=float, device="cpu"),
    ]
    params = [BED.depth, cfg.k, cfg.n, cfg.foot_radius, cfg.max_sink]
    wp.launch(
        carve, dim=(1, 1), inputs=[elevations, offsets, feet, *inputs, *grid, *params], device="cpu"
    )
    return elevations.numpy().reshape(nrow, ncol) * BED.depth


def test_snow_sinkage_carries_the_load_up_to_the_cap() -> None:
    cfg = SoilCfg(k=3.0e5, n=1.0, max_sink=0.07, foot_radius=0.03)
    r = cfg.foot_radius
    loads = [0.0, 5.0, 50.0, 1.0e5]  # the 50 N sphere sinks past its radius
    z = np.array([BED.depth - press(cfg, load).min() for load in loads])
    area = math.pi * np.where(z < r, 2 * r * z - z**2, r**2)
    np.testing.assert_allclose((cfg.k * z * area)[:3], loads[:3], rtol=1e-4, atol=1e-3)
    assert z[2] > r
    assert z[3] == pytest.approx(cfg.max_sink)


def test_snow_print_is_the_foot_wide_once_sunk_past_its_radius() -> None:
    prints = [(press(SNOW, load) < BED.depth).sum() for load in (1.0, 5.0, 50.0, 1.0e5)]
    assert prints[0] < prints[1] < prints[2] == prints[3]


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
    stones = gravel.stones(patch).values()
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
        GravelCfg(stone=0.05).stones(Patch(1.0, 1.0, 0.04))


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
    for stone in GravelCfg().stones(patch).values():
        assert isinstance(stone.spawn, CuboidCfg)
        assert stone.init_state.pos[2] - stone.spawn.size[2] / 2 == pytest.approx(0.001)
    origin, identity = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    soil = newton.ModelBuilder()
    SoilCfg().world_hook(patch)(soil, 0, origin, identity)
    assert np.asarray(soil.shape_transform[0])[2] == pytest.approx(patch.z - patch.depth)


def test_an_elevated_pit_stands_on_the_runways_and_piles_slope_up_to_it() -> None:
    patch = StripLayout(pit_depth=0.2, ramp_length=0.3, elevated=True).pit
    assert (patch.z, patch.floor_z) == (0.2, None)
    x = torch.tensor([0.0, 0.15, 0.3, 1.0, 1.85])
    torch.testing.assert_close(
        patch.sloped_surface(x, torch.zeros(5), edge=0.3), torch.tensor([0.0, 0.1, 0.2, 0.2, 0.1])
    )
    torch.testing.assert_close(
        patch.sloped_surface(x, torch.zeros(5), edge=0.0), torch.full((5,), 0.2)
    )
    assert StripLayout(ramp_length=0.0).pit.floor_z is None  # straight walls: a flat-floored box


def test_only_water_takes_the_ramps_as_its_floor() -> None:
    env_cfg = SimpleNamespace(scene=SimpleNamespace())
    for ground in (GravelCfg(), SoilCfg(), FoamCfg(), IceCfg()):
        with pytest.raises(ValueError, match="flat floor"):
            ground.add(env_cfg, LAYOUT.pit)
    WaterCfg().add(env_cfg, LAYOUT.pit)


def test_walls_stand_around_a_raised_patch_and_a_dug_one_has_the_ground() -> None:
    scene = SimpleNamespace()
    raised = Patch(1.0, 0.6, 0.2, x=0.5, y=0.1, z=0.3, dug=False)
    add_walls(SimpleNamespace(scene=scene), "Bed", raised, 0.01)
    (x0, y0, z0), (x1, y1, z1) = raised.bounds
    parts = vars(scene)
    assert sorted(parts) == ["Bed_wall_x0", "Bed_wall_x1", "Bed_wall_y0", "Bed_wall_y1"]
    for box in parts.values():
        c, s = np.asarray(box.init_state.pos), np.asarray(box.spawn.size) / 2
        overlap = np.minimum(c + s, (x1, y1, z1)) - np.maximum(c - s, (x0, y0, z0))
        assert (overlap <= 1e-9).any()  # apart along some axis: no part reaches into the patch
        assert (c[2] - s[2], c[2] + s[2]) == pytest.approx(
            (z0, z1)
        )  # on the ground, up to the surface
    dug = SimpleNamespace()
    add_walls(SimpleNamespace(scene=dug), "Bed", Patch(1.0, 0.6, 0.2), 0.01)
    assert not vars(dug)


@pytest.mark.parametrize("pile", [SAND_PILE, SNOW_PILE, MUD_PILE])
def test_piles_stand_on_the_ground(pile: GroundCfg) -> None:
    env_cfg = SimpleNamespace(scene=SimpleNamespace())
    with pytest.raises(ValueError, match="pile"):
        pile.add(env_cfg, Patch(1.0, 1.0, 0.1))


def test_snow_keeps_its_prints_and_memory_foam_fills_them_back() -> None:
    printed = press(SNOW, 50.0)
    sunk = printed < BED.depth
    np.testing.assert_allclose(press(SNOW, 0.0, printed), printed)  # plastic
    np.testing.assert_allclose(
        press(SNOW, 0.0, printed, rise_by=0.01)[sunk], printed[sunk] + 0.01, rtol=1e-6
    )
    np.testing.assert_allclose(
        press(SNOW, 0.0, printed, rise_by=1.0), BED.depth
    )  # back at rest, not above
    assert press(SNOW, 100.0, printed, rise_by=0.01).min() < printed.min()  # sinks at once


def test_memory_foam_carries_a_standing_anymal_foot_below_its_cap() -> None:
    z = BED.depth - press(MEMORY_FOAM, 150.0).min()
    assert 0.02 < z < MEMORY_FOAM.max_sink


def test_grounds_name_their_prims_after_the_patch() -> None:
    scene = SimpleNamespace()
    env_cfg = SimpleNamespace(scene=scene)
    FoamCfg().add(env_cfg, Patch(1.0, 1.0, 0.1, name="a"))
    FoamCfg().add(env_cfg, Patch(1.0, 1.0, 0.1, x=2.0, name="b"))
    WaterCfg().add(env_cfg, Patch(1.0, 1.0, 0.1, x=4.0, name="c", dug=False))
    names = set(vars(scene))
    assert {"a_foam", "b_foam", "c_pool_wall_x0"} <= names


def test_immovable_shapes_of_a_world_stop_colliding_with_one_another() -> None:
    import newton  # noqa: PLC0415

    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.1)  # another world's
    builder.begin_world()
    static = builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.1)
    kinematic = builder.add_shape_box(builder.add_body(is_kinematic=True), hx=0.1, hy=0.1, hz=0.1)
    foot = builder.add_shape_sphere(builder.add_body(), radius=0.03)
    hidden = builder.add_shape_box(
        -1, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(collision_group=0)
    )
    immovable_apart(builder, 0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
    builder.end_world()
    groups = builder.shape_collision_group
    assert (groups[static], groups[kinematic], groups[foot], groups[hidden], groups[0]) == (
        -1,
        -1,
        1,
        0,
        1,
    )


def test_a_foot_on_the_soil_carves_nothing_until_the_step_after_its_reset() -> None:
    if not torch.cuda.is_available():
        pytest.skip("the soil runs its kernels on torch's CUDA stream")
    from oamt.grounds.soil import SoilField  # noqa: PLC0415

    device, (nrow, ncol) = "cuda", SNOW.grid(BED)
    (x0, y0, _), (x1, y1, _) = BED.bounds
    # reset onto the bed's middle, while the contacts still carry the load from before the reset
    foot = torch.tensor([[[0.2, 0.0, 0.0]]], device=device)
    load = torch.tensor([[[0.0, 0.0, 50.0]]], device=device)
    env = SimpleNamespace(
        _sim_step_counter=8, scene=SimpleNamespace(env_origins=torch.zeros(1, 3, device=device))
    )
    soil = object.__new__(SoilField)
    vars(soil).update(  # its fields, faked without the Newton model
        cfg=SNOW,
        patch=BED,
        env=env,
        base=-BED.depth,
        feet=[0],
        sensor_feet=[0],
        grid=(x0, y0, (x1 - x0) / (ncol - 1), (y1 - y0) / (nrow - 1), nrow, ncol),
        elevations=wp.zeros(nrow * ncol, dtype=float, device=device),
        offsets=torch.zeros(1, dtype=torch.int32, device=device),
        rest=torch.ones(nrow * ncol, device=device),
        reset_at=torch.zeros(1, dtype=torch.long, device=device),
        robot=SimpleNamespace(data=SimpleNamespace(body_pos_w=SimpleNamespace(torch=foot))),
        sensor=SimpleNamespace(data=SimpleNamespace(net_forces_w=SimpleNamespace(torch=load))),
    )
    soil.reset(torch.tensor([0], device=device))
    soil.update()
    assert soil.elevations.numpy().min() == 1.0
    env._sim_step_counter += 4  # noqa: SLF001  # the next env step's physics: the contacts are the reset robot's
    soil.update()
    assert soil.elevations.numpy().min() < 1.0
