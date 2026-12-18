"""Where Isaac Lab's generator puts the rough sub-terrains."""

from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGenerator
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import replace

from oamt.terrain.rough import column_sub_terrains


def test_column_names_agree_with_the_generated_terrain() -> None:
    sub_terrains = {
        "stairs": replace(ROUGH_TERRAINS_CFG.sub_terrains["pyramid_stairs"], proportion=0.7),
        "flat": MeshPlaneTerrainCfg(proportion=0.3),
    }
    cfg = replace(
        ROUGH_TERRAINS_CFG, num_rows=1, num_cols=10, curriculum=True, sub_terrains=sub_terrains
    )
    raised = TerrainGenerator(cfg, device="cpu").terrain_origins[0, :, 2] > 0.0
    assert column_sub_terrains(cfg) == ["stairs" if r else "flat" for r in raised]
