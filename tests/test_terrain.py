"""Tile-grid bookkeeping of the compliant ground: level balance and the position -> tile lookup."""

import numpy as np
import pytest
import torch
from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import replace

from oamt.tasks.anymal_d.bench import BenchFlatVariedEnvCfg, BenchMixedEnvCfg
from oamt.tasks.g1.bench import G1BenchFlatVariedEnvCfg
from oamt.terrain import layout
from oamt.terrain.mixed import (
    COMPLIANT_TILE,
    MixedTerrainImporterCfg,
    SunkenFlatTerrainCfg,
    column_sub_terrains,
    slippery_levels,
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


def test_slippery_tiles_spread_evenly_over_the_friction_levels() -> None:
    levels = slippery_levels(60, [0.3, 0.45, 0.6], 0.5, seed=0)
    slippery = levels[np.isfinite(levels)]
    assert len(slippery) == 30
    assert sorted(np.unique(slippery, return_counts=True)[1].tolist()) == [10, 10, 10]
    np.testing.assert_array_equal(levels, slippery_levels(60, [0.3, 0.45, 0.6], 0.5, seed=0))
    assert np.isinf(slippery_levels(60, [], 0.0, seed=0)).all()  # none by default


@pytest.mark.parametrize("cfg_class", [BenchFlatVariedEnvCfg, G1BenchFlatVariedEnvCfg])
def test_varied_flat_ground_is_mixed_without_the_rough_columns(cfg_class: type) -> None:
    flat, mixed = cfg_class().scene.terrain, BenchMixedEnvCfg().scene.terrain
    assert isinstance(flat, MixedTerrainImporterCfg) and isinstance(mixed, MixedTerrainImporterCfg)
    assert set(column_sub_terrains(flat.terrain_generator)) == {COMPLIANT_TILE}
    for field in ("stiffness", "damping", "friction", "slippery_share"):
        assert getattr(flat, field) == getattr(mixed, field)
    # without the curriculum the robots must start on every row
    assert flat.max_init_terrain_level is None and cfg_class().curriculum.terrain_levels is None
    assert set(ROUGH_TERRAINS_CFG.sub_terrains) < set(mixed.terrain_generator.sub_terrains)
