"""Isaac Lab's rough terrain generator plus flat compliant tiles in some of its curriculum columns."""

from __future__ import annotations

import numpy as np
import torch
import trimesh
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.terrains import (
    SubTerrainBaseCfg,
    TerrainGeneratorCfg,
    TerrainImporter,
    TerrainImporterCfg,
)
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass

from oamt.terrain.heightmap import box_mesh
from oamt.terrain.layout import contact_levels, tile_value
from oamt.terrain.tiles import spawn_tile, tile_prim_name

COMPLIANT_TILE = "compliant_flat"
BOX_THICKNESS = 0.5


def sunken_flat_terrain(
    difficulty: float, cfg: SunkenFlatTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """A plane `depth` below the tile surface, out of reach under the compliant box placed there."""
    origin = np.array((cfg.size[0] / 2, cfg.size[1] / 2, 0.0))
    return [make_plane(cfg.size, -cfg.depth, center_zero=False)], origin


@configclass
class SunkenFlatTerrainCfg(SubTerrainBaseCfg):
    function = sunken_flat_terrain
    depth: float = 2.0


def column_sub_terrains(gen: TerrainGeneratorCfg) -> list[str]:
    """Sub-terrain name of each column, as `TerrainGenerator` assigns them in curriculum mode."""
    names = list(gen.sub_terrains)
    proportions = np.array([gen.sub_terrains[n].proportion for n in names])
    cum = np.cumsum(proportions / proportions.sum())
    return [names[np.min(np.where(j / gen.num_cols + 0.001 < cum)[0])] for j in range(gen.num_cols)]


class MixedTerrainImporter(TerrainImporter):
    """Compliant boxes on the `COMPLIANT_TILE` tiles of the generator terrain.

    The parent builds every sub-terrain; the stiffness levels are spread over those tiles as evenly as their
    count allows (60 tiles over 8 levels with the rough preset), shuffled.
    """

    cfg: MixedTerrainImporterCfg
    compliant_tiles: list[tuple[int, int, float]]  # (row, column, stiffness)
    tile_stiffness: torch.Tensor  # (num_rows, num_cols) [N/m], 0 on the other tiles
    # the generator terrain and the compliant boxes, world frame, for `oamt.terrain.heightmap`
    surface_meshes: list[trimesh.Trimesh]

    def __init__(self, cfg: MixedTerrainImporterCfg) -> None:
        gen = cfg.terrain_generator
        if gen is None or not gen.curriculum:
            raise ValueError("MixedTerrainImporter needs a terrain generator with the curriculum.")
        self.surface_meshes = []
        super().__init__(cfg)
        stiffness, damping = contact_levels(cfg.stiffness, cfg.damping)
        tiles = [
            (i, j)
            for j, name in enumerate(column_sub_terrains(gen))
            if name == COMPLIANT_TILE
            for i in range(gen.num_rows)
        ]
        levels = np.random.default_rng(cfg.layout_seed).permutation(
            np.arange(len(tiles)) % len(stiffness)
        )
        assert self.terrain_origins is not None
        origins = self.terrain_origins.cpu().numpy()
        self.compliant_tiles = []
        self.tile_stiffness = torch.zeros(gen.num_rows, gen.num_cols, device=self.device)
        for (i, j), level in zip(tiles, levels, strict=True):
            prim_path = f"{cfg.prim_path}/{tile_prim_name(i, j, stiffness[level])}"
            self.compliant_tiles.append((i, j, float(stiffness[level])))
            self.tile_stiffness[i, j] = float(stiffness[level])
            center = (float(origins[i, j, 0]), float(origins[i, j, 1]))
            spawn_tile(
                prim_path,
                cfg.physics_material,
                center,
                gen.size,
                BOX_THICKNESS,
                stiffness[level],
                damping[level],
            )
            self.terrain_prim_paths.append(prim_path)
            self.surface_meshes.append(
                box_mesh((*gen.size, BOX_THICKNESS), (*center, -0.5 * BOX_THICKNESS))
            )

    def import_mesh(self, name: str, mesh: trimesh.Trimesh) -> None:
        """Keeps the mesh: Isaac Lab 3's importer no longer does."""
        super().import_mesh(name, mesh)
        self.surface_meshes.append(mesh)

    def stiffness_at(self, positions_w: torch.Tensor) -> torch.Tensor:
        """Stiffness [N/m] of the ground below world positions, (..., 2|3) -> (...).

        Positions on the rigid border read the nearest edge tile.
        """
        gen = self.cfg.terrain_generator
        assert gen is not None
        return tile_value(self.tile_stiffness, positions_w, gen.size)


@configclass
class MixedTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = MixedTerrainImporter
    terrain_type: str = "generator"
    physics_material: RigidBodyMaterialBaseCfg = RigidBodyMaterialBaseCfg()
    stiffness: list[float] = [0.0]  # [N/m], 0 = rigid
    damping: list[float] = [0.0]
    layout_seed: int = 0
