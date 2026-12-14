"""The arena task's env: builds the frame and the ground of `Arena.arena`."""

from __future__ import annotations

import math

from isaaclab.envs import ManagerBasedRLEnv

from oamt.arena.env import Arena
from oamt.grounds.base import immovable_apart, newton_hooks, on_newton
from oamt.sand.mpm import kinematic_box_cfg
from oamt.strip.layout import PITS
from oamt.strip.scene import ground_cfg


class ArenaEnv(ManagerBasedRLEnv):
    cfg: Arena

    def __init__(self, cfg: Arena, render_mode: str | None = None, **kwargs: object) -> None:
        arena, newton = cfg.arena, on_newton(cfg)
        if arena.ground not in PITS:
            raise ValueError(f"no arena for {arena.ground!r}; one of {', '.join(PITS)}")
        if (
            not -arena.reach <= arena.margin < arena.size / 2
            or not 0.0 <= arena.reach <= arena.border
        ):
            raise ValueError("targets need -reach <= margin < size / 2 and 0 <= reach <= border")
        ground, patch = ground_cfg(arena.ground, newton), arena.patch
        cfg.walk(0.0, arena.size + 2 * arena.border, ground.contact_margin)
        drop = arena.depth if arena.ground == "water" else 0.0  # onto the pool's floor
        cfg.events.reset_base.params["pose_range"] = {
            "yaw": (-math.pi, math.pi),
            "z": (-drop, -drop),
        }
        cfg.episode_length_s = arena.max_time
        for box in arena.boxes():
            box_cfg = kinematic_box_cfg(
                f"{{ENV_REGEX_NS}}/Arena_{box.name}", box.size, box.center, ground.contact_margin
            )
            setattr(cfg.scene, f"arena_{box.name}", box_cfg)
        ground.add(cfg, patch)
        cfg.events.grounds.params = {"grounds": [(ground, patch)]}
        with newton_hooks(*[ground.world_hook(patch), immovable_apart] if newton else []):
            super().__init__(cfg, render_mode, **kwargs)
