"""The env of the tiles tasks: robot placement and one record per episode."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import cast

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn

from oamt.tiles.env import Tiles


class TilesEnv(ManagerBasedRLEnv):
    """With n tile commands, env i walks command i % n on tile (i // n) % num_tiles, in row-major order.

    A step's finished episodes come out as `extras["episodes"]`, one record per episode with its env index.
    """

    cfg: Tiles

    def __init__(self, cfg: Tiles, render_mode: str | None = None, **kwargs: object) -> None:
        groups = cfg.tile_groups()
        num_rows, num_cols, n = len(groups), len(groups[0]), len(cfg.tile_commands)
        if cfg.scene.num_envs % (num_rows * num_cols * n):
            raise ValueError(
                f"num_envs must be a multiple of {num_rows * num_cols} tiles x {n} commands, "
                f"got {cfg.scene.num_envs}"
            )
        super().__init__(cfg, render_mode, **kwargs)  # resets nothing
        terrain = self.scene.terrain
        assert terrain is not None and terrain.terrain_origins is not None
        tile = (torch.arange(self.num_envs, device=self.device) // n) % (num_rows * num_cols)
        rows, cols = tile // num_cols, tile % num_cols
        terrain.env_origins[:] = terrain.terrain_origins[rows, cols]
        self.tiles = [
            {"row": r, "col": c, "groups": groups[r][c]}
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
        ]
        self._lin_err = torch.zeros(self.num_envs, device=self.device)
        self._yaw_err = torch.zeros(self.num_envs, device=self.device)
        self._steps = torch.zeros(self.num_envs, device=self.device)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        self.extras["episodes"] = []  # filled by this step's resets
        out = super().step(action)
        # envs reset this step hold their reset state, not a step of either episode
        going = ~self.reset_buf
        data = self.scene["robot"].data
        command = self.command_manager.get_command("base_velocity")
        self._lin_err += going * (data.root_lin_vel_b.torch[:, :2] - command[:, :2]).norm(dim=1)
        self._yaw_err += going * (data.root_ang_vel_b.torch[:, 2] - command[:, 2]).abs()
        self._steps += going
        return out

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ended = ids[self.episode_length_buf[ids] > 0]  # the first reset ends no episode
        lengths = (self.episode_length_buf[ended] * self.step_dt).tolist()
        steps = self._steps[ended].clamp(min=1.0)
        lin, yaw = (self._lin_err[ended] / steps).tolist(), (self._yaw_err[ended] / steps).tolist()
        fell = self.termination_manager.terminated[ended].tolist()
        commands = self.cfg.tile_commands
        finished = [
            {
                "env": i,
                **self.tiles[i],
                "command": list(commands[i % len(commands)]),
                "fell": f,
                "fall_time_s": t if f else None,
                "lin_vel_err": e,
                "yaw_rate_err": y,
            }
            for i, f, t, e, y in zip(ended.tolist(), fell, lengths, lin, yaw, strict=True)
        ]
        super()._reset_idx(env_ids)
        self._lin_err[ids] = 0.0
        self._yaw_err[ids] = 0.0
        self._steps[ids] = 0.0
        self.extras.setdefault("episodes", []).extend(finished)

    @staticmethod
    def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
        """Per tile group and over "all": the fall rate and the tracking errors of upright robots."""
        groups: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
        for r in records:
            for name in (*cast(list[str], r["groups"]), "all"):
                groups[name].append(r)
        log = {}
        for name, group in groups.items():
            upright = [r for r in group if not r["fell"]]
            log[f"Tiles/{name}/fell"] = 1.0 - len(upright) / len(group)
            for key in ("lin_vel_err", "yaw_rate_err"):
                values = [cast(float, r[key]) for r in upright]
                log[f"Tiles/{name}/{key}"] = sum(values) / len(values) if values else math.nan
        return log
