"""The env of the Mixed per-tile task: robot placement and one record per episode."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import cast

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn

from oamt.mixed_tiles.env import COMMANDS, MixedTilesEnvCfg
from oamt.terrain.mixed import MixedTerrainImporter, column_sub_terrains


def tile_group(terrain: str, stiffness: float | None) -> str:
    if stiffness is None:
        return terrain
    return f"compliant k={stiffness:.0e}" if stiffness > 0 else "compliant rigid"


class TilesEnv(ManagerBasedRLEnv):
    """Env i walks `COMMANDS[i % len(COMMANDS)]` on tile (i // len(COMMANDS)) % num_tiles, in row-major order.

    A step's finished episodes come out as `extras["episodes"]` (one record per episode, with its env index) and as
    their fall rate and tracking errors per tile group in `extras["log"]["Tiles/..."]` (`episode_log`).
    """

    cfg: MixedTilesEnvCfg

    def __init__(
        self, cfg: MixedTilesEnvCfg, render_mode: str | None = None, **kwargs: object
    ) -> None:
        gen = cfg.scene.terrain.terrain_generator
        assert gen is not None
        num_tiles = gen.num_rows * gen.num_cols
        if cfg.scene.num_envs % (num_tiles * len(COMMANDS)):
            raise ValueError(
                f"num_envs must be a multiple of {num_tiles} tiles x {len(COMMANDS)} commands, "
                f"got {cfg.scene.num_envs}"
            )
        super().__init__(cfg, render_mode, **kwargs)  # resets nothing
        terrain = cast(MixedTerrainImporter, self.scene.terrain)
        assert terrain.terrain_origins is not None
        tile = (torch.arange(self.num_envs, device=self.device) // len(COMMANDS)) % num_tiles
        rows, cols = tile // gen.num_cols, tile % gen.num_cols
        terrain.terrain_levels[:], terrain.terrain_types[:] = rows, cols
        terrain.env_origins[:] = terrain.terrain_origins[rows, cols]
        names, compliant = (
            column_sub_terrains(gen),
            {(r, c): k for r, c, k in terrain.compliant_tiles},
        )
        self.tiles = [
            {"row": r, "col": c, "group": tile_group(names[c], compliant.get((r, c)))}
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
        ]
        self._lin_err = torch.zeros(self.num_envs, device=self.device)
        self._yaw_err = torch.zeros(self.num_envs, device=self.device)
        self._steps = torch.zeros(self.num_envs, device=self.device)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        self.extras["episodes"] = []  # filled by this step's resets
        out = super().step(action)
        # the errors of the robots still in their episode; an episode's last step counts toward no record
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
        finished = [
            {
                "env": i,
                **self.tiles[i],
                "command": list(COMMANDS[i % len(COMMANDS)]),
                "fell": f,
                "fall_time_s": t if f else None,
                "lin_vel_err": e,
                "yaw_rate_err": y,
            }
            for i, f, t, e, y in zip(ended.tolist(), fell, lengths, lin, yaw, strict=True)
        ]
        super()._reset_idx(env_ids)  # starts a fresh episode log
        self._lin_err[ids] = 0.0
        self._yaw_err[ids] = 0.0
        self._steps[ids] = 0.0
        if finished:
            self.extras.setdefault("episodes", []).extend(finished)
            self.extras["log"].update(self.episode_log(finished))

    @staticmethod
    def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
        """Per tile group and over "all": the fall rate and the tracking errors of the robots that did not fall."""
        groups: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
        for r in records:
            groups[cast(str, r["group"])].append(r)
            groups["all"].append(r)
        log = {}
        for name, group in groups.items():
            upright = [r for r in group if not r["fell"]]
            log[f"Tiles/{name}/fell"] = 1.0 - len(upright) / len(group)
            for key in ("lin_vel_err", "yaw_rate_err"):
                values = [cast(float, r[key]) for r in upright]
                log[f"Tiles/{name}/{key}"] = sum(values) / len(values) if values else math.nan
        return log
