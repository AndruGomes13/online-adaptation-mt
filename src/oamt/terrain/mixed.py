"""Isaac Lab's rough terrain generator plus compliant tiles (some slippery) and sand pits in some curriculum columns."""

from __future__ import annotations

import math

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
from oamt.terrain.heightmap import box_mesh
from oamt.terrain.layout import contact_levels, grid_min, tile_value
from oamt.terrain.tiles import spawn_sand_pit, spawn_tile, tile_prim_name

COMPLIANT_TILE = "compliant_flat"
SAND_TILE = "sand_pit"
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
    """Compliant boxes on the `COMPLIANT_TILE` tiles, `slippery_share` of them slippery; sand pits on `SAND_TILE`.

    The parent builds every sub-terrain; the stiffness levels are spread over those tiles as evenly as their
    count allows (60 tiles over 8 levels in Mixed, 50 in Mixed-Sand), shuffled. The slippery tiles are drawn apart from
    the stiffness levels, so any stiffness can be slippery, and spread evenly over the friction levels.
    The sand pits deepen linearly down the rows; `oamt.sand.rft_action` reads their sand from `sand_tiles`.
    """

    cfg: MixedTerrainImporterCfg
    compliant_tiles: list[tuple[int, int, float]]  # (row, column, stiffness)
    tile_stiffness: torch.Tensor  # (num_rows, num_cols) [N/m], 0 on the other tiles
    # the generator terrain, the compliant boxes and the sand surfaces, world frame, for `oamt.terrain.heightmap`
    surface_meshes: list[trimesh.Trimesh]
    # (num_rows, num_cols), the slippery tiles' friction, inf on the other tiles
    tile_friction: torch.Tensor
    sand_tiles: SandTiles | None  # None without a sand column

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
        friction = slippery_levels(len(tiles), cfg.friction, cfg.slippery_share, cfg.layout_seed)
        assert self.terrain_origins is not None
        origins = self.terrain_origins.cpu().numpy()
        self.compliant_tiles = []
        self.tile_stiffness = torch.zeros(gen.num_rows, gen.num_cols, device=self.device)
        self.tile_friction = torch.full((gen.num_rows, gen.num_cols), math.inf, device=self.device)
        for (i, j), level, mu in zip(tiles, levels, friction, strict=True):
            slippery = math.isfinite(mu)
            name = tile_prim_name(i, j, stiffness[level], slippery)
            prim_path = f"{cfg.prim_path}/{name}"
            self.compliant_tiles.append((i, j, float(stiffness[level])))
            self.tile_stiffness[i, j] = float(stiffness[level])
            self.tile_friction[i, j] = float(mu)
            center = (float(origins[i, j, 0]), float(origins[i, j, 1]))
            spawn_tile(
                prim_path,
                cfg.physics_material,
                center,
                gen.size,
                BOX_THICKNESS,
                stiffness[level],
                damping[level],
                float(mu) if slippery else None,
            )
            self.terrain_prim_paths.append(prim_path)
            self.surface_meshes.append(
                box_mesh((*gen.size, BOX_THICKNESS), (*center, -0.5 * BOX_THICKNESS))
            )
        self.sand_tiles = self._spawn_sand_pits(origins)

    def import_mesh(self, name: str, mesh: trimesh.Trimesh) -> None:
        """Also keeps the mesh, for the height map."""
        super().import_mesh(name, mesh)
        self.surface_meshes.append(mesh)

    def _spawn_sand_pits(self, origins: np.ndarray) -> SandTiles | None:
        cfg, gen = self.cfg, self.cfg.terrain_generator
        assert gen is not None
        columns = [j for j, name in enumerate(column_sub_terrains(gen)) if name == SAND_TILE]
        if not columns:
            return None
        depths = np.linspace(*cfg.sand_depth_range, gen.num_rows)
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
                # the sand's surface, for the height map
                self.surface_meshes.append(
                    box_mesh((*gen.size, BOX_THICKNESS), (*center, -0.5 * BOX_THICKNESS))
                )
        depth = torch.zeros(gen.num_rows, gen.num_cols)
        depth[:, columns] = torch.tensor(depths, dtype=torch.float).unsqueeze(1)
        x_min, y_min = grid_min(gen.num_rows, gen.num_cols, gen.size)
        return SandTiles(depth.to(self.device), x_min, y_min, gen.size, cfg.sand_rim)

    def stiffness_at(self, positions_w: torch.Tensor) -> torch.Tensor:
        """Stiffness [N/m] of the ground below world positions, (..., 2|3) -> (...).

        Positions on the rigid border read the nearest edge tile.
        """
        gen = self.cfg.terrain_generator
        assert gen is not None
        return tile_value(self.tile_stiffness, positions_w, gen.size)

    def friction_at(self, positions_w: torch.Tensor) -> torch.Tensor:
        """Friction of the slippery tile below world positions, inf elsewhere, (..., 2|3) -> (...).

        It caps the contact's friction ("min" combine); elsewhere the ground's 1.0 under "multiply" leaves the
        robot's own.
        """
        gen = self.cfg.terrain_generator
        assert gen is not None
        return tile_value(self.tile_friction, positions_w, gen.size)


def slippery_levels(num_tiles: int, friction: list[float], share: float, seed: int) -> np.ndarray:
    """Friction per tile: `round(share * num_tiles)` tiles spread evenly over the `friction` levels, inf on the rest.

    Drawn from a stream of its own, so the stiffness layout of a seed does not change with the slippery tiles.
    """
    num_slippery = round(share * num_tiles)
    levels = np.full(num_tiles, math.inf)
    if num_slippery == 0:
        return levels
    chosen = np.random.default_rng((seed, 1)).permutation(num_tiles)[:num_slippery]
    levels[chosen] = np.asarray(friction, dtype=float)[np.arange(num_slippery) % len(friction)]
    return levels


@configclass
class MixedTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = MixedTerrainImporter
    terrain_type: str = "generator"
    physics_material: RigidBodyMaterialBaseCfg = RigidBodyMaterialBaseCfg()
    stiffness: list[float] = [0.0]  # [N/m], 0 = rigid
    damping: list[float] = [0.0]
    friction: list[float] = []  # static = dynamic friction levels of the slippery tiles
    slippery_share: float = 0.0  # share of the compliant tiles that are slippery
    layout_seed: int = 0
    # [m] sand in the pits of the `SAND_TILE` columns, easiest row to hardest
    sand_depth_range: tuple[float, float] = (0.05, 0.3)
    sand_rim: float = 0.1  # [m] of rigid ground inside each pit tile's edges
