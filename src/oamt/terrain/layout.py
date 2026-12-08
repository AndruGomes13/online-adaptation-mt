"""Tile-grid helpers of the compliant ground, simulator-free. Rows index x, columns index y, grid centred on the origin."""

import numpy as np
import torch


def contact_levels(stiffness: list[float], damping: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Validate the levels and broadcast a single damping; damping is zeroed on rigid levels (k = 0)."""
    if not stiffness:
        raise ValueError("At least one stiffness level is required.")
    if len(damping) == 1:
        damping = list(damping) * len(stiffness)
    if len(damping) != len(stiffness):
        raise ValueError(f"'damping' needs 1 or {len(stiffness)} entries, got {len(damping)}.")
    k, c = np.asarray(stiffness, dtype=float), np.asarray(damping, dtype=float)
    if (k < 0.0).any() or (c < 0.0).any():
        raise ValueError("Stiffness and damping must be non-negative.")
    return k, np.where(k > 0.0, c, 0.0)


def tile_levels(num_levels: int, num_rows: int, num_cols: int, seed: int) -> np.ndarray:
    """Level index per tile, (num_rows, num_cols): equal tiles per level, shuffled deterministically."""
    num_tiles = num_rows * num_cols
    if num_tiles % num_levels != 0:
        raise ValueError(f"{num_levels} levels do not divide {num_tiles} tiles evenly.")
    level_ids = np.arange(num_tiles) % num_levels
    np.random.default_rng(seed).shuffle(level_ids)
    return level_ids.reshape(num_rows, num_cols)


def grid_min(num_rows: int, num_cols: int, tile_size: tuple[float, float]) -> tuple[float, float]:
    return -0.5 * num_rows * tile_size[0], -0.5 * num_cols * tile_size[1]


def tile_index(
    positions_w: torch.Tensor, num_rows: int, num_cols: int, tile_size: tuple[float, float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """(rows, cols) of the tile below world positions (..., 2|3); border positions map to the nearest tile."""
    size_x, size_y = tile_size
    x_min, y_min = grid_min(num_rows, num_cols, tile_size)
    rows = ((positions_w[..., 0] - x_min) / size_x).floor().long().clamp(0, num_rows - 1)
    cols = ((positions_w[..., 1] - y_min) / size_y).floor().long().clamp(0, num_cols - 1)
    return rows, cols


def tile_value(
    grid: torch.Tensor, positions_w: torch.Tensor, tile_size: tuple[float, float]
) -> torch.Tensor:
    """grid[row, col] of the tile below world positions, (..., 2|3) -> (...)."""
    rows, cols = tile_index(positions_w, *grid.shape, tile_size)
    return grid[rows, cols]


def balanced_assignment(
    num_envs: int, num_rows: int, num_cols: int, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """(rows, cols) per env, round-robin over the tiles."""
    flat = torch.arange(num_envs, device=device) % (num_rows * num_cols)
    return flat // num_cols, flat % num_cols
