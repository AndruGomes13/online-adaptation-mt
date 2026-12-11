"""Isaac Lab's rough terrain generator plus flat compliant tiles and sand pits in some of its curriculum columns."""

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

from oamt.sand.rft_kernels import SandTiles
from oamt.terrain.layout import contact_levels, grid_min, tile_value
from oamt.terrain.tiles import spawn_sand_pit, spawn_tile, tile_prim_name

COMPLIANT_TILE = "compliant_flat"
SAND_TILE = "sand_pit"
BOX_THICKNESS = 0.5


def sand_depths(depth_range: tuple[float, float], num_rows: int) -> np.ndarray:
    """Sand depth [m] per curriculum row: shallow on the easiest row, deep on the hardest, linear in between."""
    lo, hi = depth_range
    if not 0.0 < lo <= hi:
        raise ValueError(f"sand_depth_range must satisfy 0 < lo <= hi, got {depth_range}.")
    return np.linspace(lo, hi, num_rows) if num_rows > 1 else np.array([lo])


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
    """Compliant boxes on the `COMPLIANT_TILE` tiles of the generator terrain, sand pits on its `SAND_TILE` tiles.

    The parent builds every sub-terrain; the stiffness levels are spread over the compliant tiles as evenly as their
    count allows (60 tiles over 8 levels with the rough preset), shuffled. A sand pit's depth follows its row, the
    curriculum's difficulty (`sand_depths`); its sand is virtual, the 3D-RFT of `oamt.sand.rft_action` with
    `terrain=True`, which reads `sand_tiles`.
    """

    cfg: MixedTerrainImporterCfg
    compliant_tiles: list[tuple[int, int, float]]  # (row, column, stiffness)
    tile_stiffness: torch.Tensor  # (num_rows, num_cols) [N/m], 0 on the other tiles
    sand_tiles: SandTiles | None  # None without a sand column

    def __init__(self, cfg: MixedTerrainImporterCfg) -> None:
        gen = cfg.terrain_generator
        if gen is None or not gen.curriculum:
            raise ValueError("MixedTerrainImporter needs a terrain generator with the curriculum.")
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
        self.sand_tiles = self._spawn_sand_pits(origins)

    def _spawn_sand_pits(self, origins: np.ndarray) -> SandTiles | None:
        cfg, gen = self.cfg, self.cfg.terrain_generator
        assert gen is not None
        columns = [j for j, name in enumerate(column_sub_terrains(gen)) if name == SAND_TILE]
        if not columns:
            return None
        if not 0.0 < 2.0 * cfg.sand_rim < min(gen.size):
            raise ValueError(
                f"sand_rim must be positive and leave room for sand, got {cfg.sand_rim}."
            )
        depths = sand_depths(cfg.sand_depth_range, gen.num_rows)
        depth = torch.zeros(gen.num_rows, gen.num_cols, device=self.device)
        for j in columns:
            for i in range(gen.num_rows):
                prim_path = f"{cfg.prim_path}/sand_{i}_{j}"
                center = (float(origins[i, j, 0]), float(origins[i, j, 1]))
                spawn_sand_pit(
                    prim_path,
                    cfg.physics_material,
                    center,
                    gen.size,
                    float(depths[i]),
                    cfg.sand_rim,
                    BOX_THICKNESS,
                )
                self.terrain_prim_paths.append(prim_path)
                depth[i, j] = float(depths[i])
        x_min, y_min = grid_min(gen.num_rows, gen.num_cols, gen.size)
        return SandTiles(
            depth=depth,
            # the sunken sub-terrain's origin, at the height of its neighbours' edges
            surface_z=torch.tensor(origins[..., 2], dtype=torch.float, device=self.device),
            x_min=x_min,
            y_min=y_min,
            tile_size=gen.size,
            rim=cfg.sand_rim,
        )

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
    # [m] sand over the pits' floors, easiest row to hardest, on the `SAND_TILE` columns
    sand_depth_range: tuple[float, float] = (0.05, 0.3)
    sand_rim: float = 0.1  # [m] of rigid ground inside each pit tile's edges
