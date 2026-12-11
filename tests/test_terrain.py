"""Tile-grid bookkeeping of the compliant ground: level balance and the position -> tile lookup."""

import numpy as np
import pytest
import torch
from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import replace

from oamt.sand import rft_kernels
from oamt.terrain import layout
from oamt.terrain.mixed import (
    COMPLIANT_TILE,
    SAND_TILE,
    SunkenFlatTerrainCfg,
    column_sub_terrains,
    sand_depths,
)


def test_contact_levels_broadcast_damping_and_zero_it_on_rigid() -> None:
    k, c = layout.contact_levels([0.0, 5e3, 1e4], [100.0])
    np.testing.assert_array_equal(k, [0.0, 5e3, 1e4])
    np.testing.assert_array_equal(c, [0.0, 100.0, 100.0])
    for stiffness, damping in [([], [0.0]), ([1e3, 2e3], [1.0, 2.0, 3.0]), ([-1.0], [0.0])]:
        with pytest.raises(ValueError):
            layout.contact_levels(stiffness, damping)


def test_envs_spread_evenly_over_levels() -> None:
    levels = layout.tile_levels(8, 4, 4, seed=0)
    assert np.bincount(levels.ravel()).tolist() == [2] * 8
    np.testing.assert_array_equal(levels, layout.tile_levels(8, 4, 4, seed=0))
    rows, cols = layout.balanced_assignment(4096, 4, 4, "cpu")
    assert torch.bincount(torch.as_tensor(levels)[rows, cols]).tolist() == [512] * 8
    with pytest.raises(ValueError):
        layout.tile_levels(3, 4, 4, seed=0)


def test_tile_index_clamps_to_the_grid() -> None:
    # a 4x4 grid of 16 m tiles spans [-32, 32]
    pos = torch.tensor([[-24.0, 24.0, 0.0], [-1000.0, 1000.0, 0.0], [0.0, 0.0, 0.0]])
    rows, cols = layout.tile_index(pos, 4, 4, (16.0, 16.0))
    assert rows.tolist() == [0, 0, 2]
    assert cols.tolist() == [3, 3, 2]


def test_mixed_columns_follow_the_generator_proportions() -> None:
    sub_terrains = dict(ROUGH_TERRAINS_CFG.sub_terrains)
    sub_terrains[COMPLIANT_TILE] = SunkenFlatTerrainCfg(proportion=0.5)
    gen: TerrainGeneratorCfg = replace(
        ROUGH_TERRAINS_CFG, sub_terrains=sub_terrains, curriculum=True
    )
    columns = column_sub_terrains(gen)
    assert len(columns) == gen.num_cols
    assert columns.count(COMPLIANT_TILE) == 6  # 0.5 of a total proportion of 1.5, over 20 columns


def test_compliant_columns_are_sunken_in_the_generated_mesh() -> None:
    """`column_sub_terrains` must agree with where the generator actually puts the sunken tiles."""
    sub_terrains = {
        "random_rough": ROUGH_TERRAINS_CFG.sub_terrains["random_rough"],
        COMPLIANT_TILE: SunkenFlatTerrainCfg(proportion=0.5),
    }
    cfg = replace(
        ROUGH_TERRAINS_CFG, num_rows=1, num_cols=4, curriculum=True, sub_terrains=sub_terrains
    )
    gen = TerrainGenerator(cfg, device="cpu")
    columns = column_sub_terrains(cfg)
    for j, name in enumerate(columns):
        x, y, _ = gen.terrain_origins[0, j]
        hits, _, _ = gen.terrain_mesh.ray.intersects_location([[x, y, 5.0]], [[0.0, 0.0, -1.0]])
        z = float(hits[:, 2].max())
        if name == COMPLIANT_TILE:
            assert z == pytest.approx(-SunkenFlatTerrainCfg().depth, abs=1e-6)
        else:
            assert z > -0.5


def test_generator_tiles_round_trip_through_tile_index() -> None:
    gen = TerrainGenerator(replace(ROUGH_TERRAINS_CFG, seed=0, curriculum=True), device="cpu")
    n_rows, n_cols, size = gen.cfg.num_rows, gen.cfg.num_cols, gen.cfg.size
    origins = torch.as_tensor(gen.terrain_origins, dtype=torch.float)
    rows, cols = layout.tile_index(origins, n_rows, n_cols, size)
    assert rows.tolist() == [[i] * n_cols for i in range(n_rows)]
    assert cols.tolist() == [list(range(n_cols))] * n_rows


def test_mixed_sand_columns_split_rough_compliant_and_sand() -> None:
    sub_terrains = dict(ROUGH_TERRAINS_CFG.sub_terrains)
    sub_terrains[COMPLIANT_TILE] = SunkenFlatTerrainCfg(proportion=0.5)
    sub_terrains[SAND_TILE] = SunkenFlatTerrainCfg(proportion=0.5)
    gen = replace(ROUGH_TERRAINS_CFG, sub_terrains=sub_terrains, curriculum=True)
    columns = column_sub_terrains(gen)
    assert columns.count(COMPLIANT_TILE) == 5
    assert columns.count(SAND_TILE) == 5


def test_sand_deepens_with_the_curriculum_rows() -> None:
    assert sand_depths((0.05, 0.3), 6).tolist() == pytest.approx([0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
    assert sand_depths((0.1, 0.2), 1).tolist() == [0.1]
    for bad in [(0.0, 0.3), (0.3, 0.1)]:
        with pytest.raises(ValueError):
            sand_depths(bad, 4)


def test_sand_lookup_finds_the_generator_tiles() -> None:
    """The Warp sand lookup puts every generator tile's origin on its own tile, as `layout.tile_index` does."""
    gen = TerrainGenerator(replace(ROUGH_TERRAINS_CFG, seed=0, curriculum=True), device="cpu")
    n_rows, n_cols, size = gen.cfg.num_rows, gen.cfg.num_cols, gen.cfg.size
    depth = 0.01 * (1.0 + torch.arange(n_rows * n_cols, dtype=torch.float)).reshape(n_rows, n_cols)
    x_min, y_min = layout.grid_min(n_rows, n_cols, size)
    tiles = rft_kernels.SandTiles(depth, torch.zeros_like(depth), x_min, y_min, size, rim=0.1)
    origins = torch.as_tensor(gen.terrain_origins, dtype=torch.float).reshape(1, -1, 3)
    _, found = rft_kernels.query(tiles.geometry(), origins)
    torch.testing.assert_close(found.reshape(n_rows, n_cols), depth)
