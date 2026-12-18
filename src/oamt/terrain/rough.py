"""Isaac Lab's generated rough terrain: what its importer does not keep."""

import numpy as np
import trimesh
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporter


class RoughTerrainImporter(TerrainImporter):
    """Isaac Lab's importer, which also keeps its meshes for `oamt.terrain.heightmap`."""

    surface_meshes: list[trimesh.Trimesh]  # world frame

    def import_mesh(self, name: str, mesh: trimesh.Trimesh) -> None:
        super().import_mesh(name, mesh)
        self.surface_meshes = [mesh]


def column_sub_terrains(gen: TerrainGeneratorCfg) -> list[str]:
    """Sub-terrain name of each column, as `TerrainGenerator` assigns them in curriculum mode."""
    names = list(gen.sub_terrains)
    proportions = np.array([gen.sub_terrains[n].proportion for n in names])
    cum = np.cumsum(proportions / proportions.sum())
    return [names[np.min(np.where(j / gen.num_cols + 0.001 < cum)[0])] for j in range(gen.num_cols)]
