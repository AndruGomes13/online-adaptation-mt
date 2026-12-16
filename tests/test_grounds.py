"""The grounds: soil sinkage and prints, gravel and walls on their patch, the patch profiles."""

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab.sim import CuboidCfg

from oamt.grounds.base import GroundsTerm, Runtime, add_walls, immovable_apart
from oamt.grounds.foam import FoamCfg
from oamt.grounds.gravel import Gravel, GravelCfg
from oamt.grounds.patch import Patch
from oamt.grounds.sand import MPMSandCfg, require_apart
from oamt.grounds.soil import SNOW, Foot, SoilCfg, SoilField
from oamt.grounds.soil_kernels import carve, rise
from oamt.grounds.water import WaterCfg
from oamt.strip.layout import StripLayout
from oamt.tasks.perception import height_map
from oamt.terrain.heightmap import HeightMap

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

BED = Patch(length=0.4, width=0.4, depth=0.1)  # the foot stands at its middle, (0.2, 0)
SPHERE = Foot("foot", radius=0.03)
SOLE = Foot("foot", half_size=(0.1, 0.03))


def press(
    cfg: SoilCfg,
    load: float,
    heights: np.ndarray | None = None,
    rise_by: float = 0.0,
    foot: Foot = SPHERE,
    yaw: float = 0.0,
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
        wp.array([[yaw]], dtype=float, device="cpu"),
        wp.array([[load]], dtype=float, device="cpu"),
        wp.array([[BED.depth]], dtype=float, device="cpu"),
    ]
    params = [BED.depth, cfg.k, cfg.n, *foot.half_size, foot.radius, cfg.max_sink]
    wp.launch(
        carve, dim=(1, 1), inputs=[elevations, offsets, feet, *inputs, *grid, *params], device="cpu"
    )
    return elevations.numpy().reshape(nrow, ncol) * BED.depth


def test_snow_sinkage_carries_the_load_up_to_the_cap() -> None:
    cfg, r = SoilCfg(k=3.0e5, n=1.0, max_sink=0.07), SPHERE.radius
    loads = [0.0, 5.0, 50.0, 1.0e5]  # the 50 N sphere sinks past its radius
    z = np.array([BED.depth - press(cfg, load).min() for load in loads])
    area = math.pi * np.where(z < r, 2 * r * z - z**2, r**2)
    np.testing.assert_allclose((cfg.k * z * area)[:3], loads[:3], rtol=1e-4, atol=1e-3)
    assert z[2] > r
    assert z[3] == pytest.approx(cfg.max_sink)


def test_snow_print_is_the_foot_wide_once_sunk_past_its_radius() -> None:
    prints = [(press(SNOW, load) < BED.depth).sum() for load in (1.0, 5.0, 50.0, 1.0e5)]
    assert prints[0] < prints[1] < prints[2] == prints[3]


def test_a_flat_sole_sinks_by_its_area_and_prints_its_outline_turned_with_the_foot() -> None:
    (a, b), load = SOLE.half_size, 200.0
    z = BED.depth - press(SNOW, load, foot=SOLE).min()
    assert z == pytest.approx(load / (SNOW.k * 4 * a * b), rel=1e-4)

    def extent(heights: np.ndarray) -> tuple[float, float]:
        """Length of the print along x and along y [m]."""
        rows, cols = np.nonzero(heights < BED.depth)
        return (np.ptp(cols) * SNOW.res, np.ptp(rows) * SNOW.res)

    # the sole's outline plus up to a cell either side
    along, across = extent(press(SNOW, load, foot=SOLE))
    assert 2 * a <= along <= 2 * a + 2 * SNOW.res and 2 * b <= across <= 2 * b + 2 * SNOW.res
    assert extent(press(SNOW, load, foot=SOLE, yaw=math.pi / 2)) == pytest.approx((across, along))
    # turned by +45 degrees, the toe points to +x +y
    turned = press(SNOW, load, foot=SOLE, yaw=math.pi / 4) < BED.depth
    row, col, d = round(BED.width / 2 / SNOW.res), round(0.2 / SNOW.res), round(0.06 / SNOW.res)
    # 6 cm out along both axes: 8.5 cm along the sole, or 8.5 cm across it
    assert turned[row + d, col + d] and not turned[row - d, col + d]


@pytest.mark.parametrize(
    "patch",
    [Patch(1.0, 0.6, 0.05, x=0.5, y=0.2), Patch(1.0, 0.6, 0.3, x=0.5, y=0.2, z=0.3, dug=False)],
)
def test_gravel_rests_on_the_floor_below_the_surface(patch: Patch) -> None:
    gravel = GravelCfg(cover=0.5)
    stones = gravel.stones(patch).values()
    cells = int(1.0 / (1.5 * 0.95 * gravel.stone)) * int(0.6 / (1.5 * 0.95 * gravel.stone))
    assert 0.3 * cells < len(stones) < 0.7 * cells
    for stone in stones:
        x, y, z = stone.init_state.pos
        assert isinstance(stone.spawn, CuboidCfg)
        height = stone.spawn.size[2]
        assert z - height / 2 == pytest.approx(patch.z - patch.depth + 0.001)
        assert z + height / 2 <= patch.z + 1e-9
        assert patch.contains(torch.tensor([x, y, 0.0])).item()


def test_a_raised_patch_lifts_the_sand_and_the_soil_base_with_it() -> None:
    import newton  # noqa: PLC0415

    patch = Patch(length=1.0, width=0.6, depth=0.3, x=0.5, y=0.2, z=0.3)
    assert patch.inside(np.array([[1.0, 0.2, 0.01], [1.0, 0.2, -0.01]])).tolist() == [
        True,
        False,
    ]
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


def _soil(foot: Foot, pos: tuple[float, ...], quat: tuple[float, ...]) -> SoilField:
    """A `SoilField` on `BED` under one foot body at `pos` and `quat` (xyzw), its fields faked without Newton."""
    if not torch.cuda.is_available():
        pytest.skip("the soil runs its kernels on torch's CUDA stream")

    device, (nrow, ncol) = "cuda", SNOW.grid(BED)
    (x0, y0, _), (x1, y1, _) = BED.bounds
    env = SimpleNamespace(
        _sim_step_counter=8, scene=SimpleNamespace(env_origins=torch.zeros(1, 3, device=device))
    )
    soil = object.__new__(SoilField)
    vars(soil).update(
        cfg=SNOW,
        foot=foot,
        offset=torch.tensor(foot.offset, device=device),
        x_axis=torch.tensor((1.0, 0.0, 0.0), device=device),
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
        robot=SimpleNamespace(
            data=SimpleNamespace(
                body_pos_w=SimpleNamespace(torch=torch.tensor([[pos]], device=device)),
                body_quat_w=SimpleNamespace(torch=torch.tensor([[quat]], device=device)),
            )
        ),
        sensor=SimpleNamespace(
            data=SimpleNamespace(
                net_forces_w=SimpleNamespace(
                    torch=torch.tensor([[[0.0, 0.0, 50.0]]], device=device)
                )
            )
        ),
    )
    return soil


def test_a_foot_on_the_soil_carves_nothing_until_the_step_after_its_reset() -> None:
    # reset onto the bed's middle, while the contacts still carry the load from before the reset
    soil = _soil(SPHERE, (0.2, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    env = soil.env
    soil.reset(torch.tensor([0], device="cuda"))
    soil.update()
    assert soil.elevations.numpy().min() == 1.0
    env._sim_step_counter += 4  # noqa: SLF001  # the next env step's physics: the contacts are the reset robot's
    soil.update()
    assert soil.elevations.numpy().min() < 1.0


def test_the_soil_prints_a_sole_at_its_offset_turned_with_the_foot_body() -> None:
    # the body turned 90 degrees left, the sole 5 cm ahead of it: on the bed's middle, along y
    sole = Foot("foot", half_size=(0.1, 0.03), offset=(0.05, 0.0, 0.0))
    soil = _soil(sole, (0.2, -0.05, 0.0), (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)))
    soil.reset(torch.tensor([0], device="cuda"))
    soil.env._sim_step_counter += 4  # noqa: SLF001
    soil.update()
    nrow, ncol = SNOW.grid(BED)
    rows, cols = np.nonzero(soil.elevations.numpy().reshape(nrow, ncol) < 1.0)
    assert np.ptp(rows) > 2 * np.ptp(cols)
    assert (rows.mean(), cols.mean()) == pytest.approx((nrow // 2, ncol // 2), abs=0.5)


def _dented_soil() -> tuple[SoilField, torch.Tensor]:
    """The soil at rest (its surface at z 0) but for one node at the bed's middle, sunk half its depth; that node."""
    soil = _soil(SPHERE, (0.2, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    x0, y0, dx, dy, nrow, ncol = soil.grid
    elevations = wp.to_torch(soil.elevations)
    elevations.fill_(1.0)
    elevations[nrow // 2 * ncol + ncol // 2] = 0.5
    return soil, torch.tensor([x0 + ncol // 2 * dx, y0 + nrow // 2 * dy], device="cuda")


def test_the_soil_surface_reads_its_carving_between_nodes_and_nan_off_the_patch() -> None:
    soil, node = _dented_soil()
    next_node = node + torch.tensor([soil.grid[2], 0.0], device="cuda")
    off = torch.tensor([-0.1, 0.0], device="cuda")
    z = soil.surface_at(torch.stack([node, (node + next_node) / 2, next_node, off])[None])
    assert z[0, :3].tolist() == pytest.approx([-0.05, -0.025, 0.0], abs=1e-6)
    assert z[0, 3].isnan()


def _height_map_over(runtime: Runtime, scene: object, device: str) -> height_map:
    """The height-map term over a pit floor 0.25 m down everywhere, with `runtime` as the env's one ground."""
    grounds = object.__new__(GroundsTerm)
    grounds._runtimes = [runtime]
    events = SimpleNamespace(
        active_terms={"interval": ["grounds"]},
        get_term_cfg=lambda _: SimpleNamespace(func=grounds),
    )
    term = object.__new__(height_map)
    term._env = SimpleNamespace(scene=scene, event_manager=events)  # ty: ignore[invalid-assignment]
    term.map = HeightMap(torch.full((2, 2), -0.25, device=device), -5.0, -5.0, 10.0, env_frame=True)
    return term


def test_the_height_map_reads_the_soil_over_its_patch_and_the_static_map_elsewhere() -> None:
    soil, node = _dented_soil()
    term = _height_map_over(soil, soil.env.scene, "cuda")
    off = torch.tensor([-0.3, 0.0], device="cuda")
    z = term.ground(torch.stack([node, off])[None])
    assert z[0].tolist() == pytest.approx([-0.05, -0.25], abs=1e-6)


def test_the_height_map_reads_the_sand_at_its_rest_surface_sloped_on_a_pile() -> None:
    # a pile 0.1 m high standing on the ground, its sides sloping over 0.3 m; flat sand is level at z
    patch = Patch(length=2.0, width=1.0, depth=0.1, z=0.1, dug=False)
    scene = SimpleNamespace(env_origins=torch.tensor([[4.0, -2.0, 0.3]]))
    env = cast("ManagerBasedEnv", SimpleNamespace(scene=scene))
    pile = MPMSandCfg(edge=0.3).start(env, patch)
    term = _height_map_over(pile, scene, "cpu")
    # the middle, halfway up a side, off the pile (the static map), in the world frame
    xy = torch.tensor([[1.0, 0.0], [1.0, 0.35], [1.0, 0.8]]) + scene.env_origins[:, :2]
    z = term.ground(xy[None])[0] - 0.3
    assert z.tolist() == pytest.approx([0.1, 0.05, -0.25], abs=1e-6)
    flat = MPMSandCfg().start(env, patch)
    assert flat.surface_at(torch.tensor([[[0.1, 0.45]]])).item() == pytest.approx(0.1)


def test_the_sand_refuses_envs_whose_patches_come_close() -> None:
    # the envs share one MPM grid: 2 m patches need their origins 2.5 m apart along x (or 1.5 m along y)
    patch = Patch(length=2.0, width=1.0, depth=0.1, z=0.1, dug=False)
    require_apart(torch.tensor([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 1.5, 0.0]]), patch)
    with pytest.raises(ValueError, match="apart"):
        require_apart(torch.tensor([[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]]), patch)


class _Scene(dict[str, object]):
    """Assets by name, and the env origins, as `InteractiveScene` gives them."""

    env_origins: torch.Tensor


def test_the_gravel_surface_is_the_top_of_each_stone_at_its_pose_and_nan_between_stones() -> None:
    tilt = math.pi / 4  # the second stone rolled 45 deg about x
    origin = torch.tensor([[5.0, 3.0, 0.5]])
    centers = torch.tensor([[[0.0, 0.0, 0.02], [1.0, 0.0, 0.03]]])
    quats = torch.tensor(
        [[[0.0, 0.0, 0.0, 1.0], [math.sin(tilt / 2), 0.0, 0.0, math.cos(tilt / 2)]]]
    )
    stones = {
        name: SimpleNamespace(spawn=CuboidCfg(size=(0.04, 0.04, 0.04))) for name in ("a", "b")
    }
    collection = SimpleNamespace(
        cfg=SimpleNamespace(rigid_objects=stones),
        body_names=["a", "b"],
        data=SimpleNamespace(
            body_pose_w=SimpleNamespace(torch=torch.cat([centers + origin, quats], -1))
        ),
    )
    scene = _Scene(bed=collection)
    scene.env_origins = origin
    gravel = Gravel(cast("ManagerBasedEnv", SimpleNamespace(scene=scene, device="cpu")), "bed")
    xy = torch.tensor([[[0.0, 0.0], [0.019, 0.0], [0.03, 0.0], [1.0, 0.0], [0.5, 0.0]]])
    top = gravel.surface_at(xy)[0]
    # flat: its top face; rolled: its top edge, sqrt(2) half edges up; off both stones: NaN
    assert top[:2].tolist() == pytest.approx([0.04, 0.04], abs=1e-6)
    assert top[3].item() == pytest.approx(0.03 + 0.02 * math.sqrt(2), abs=1e-6)
    assert top[[2, 4]].isnan().all()
