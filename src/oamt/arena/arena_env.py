"""The arena task's env: builds the frame and the ground of `Arena.arena`."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv

from oamt.arena.env import Arena
from oamt.grounds.base import immovable_apart, newton_hooks, on_newton
from oamt.sand.mpm import kinematic_box_cfg
from oamt.strip.scene import ground_cfg


class ArenaEnv(ManagerBasedRLEnv):
    cfg: Arena

    def __init__(self, cfg: Arena, render_mode: str | None = None, **kwargs: object) -> None:
        arena, newton = cfg.arena, on_newton(cfg)
        ground, patch = ground_cfg(arena.ground, newton), arena.patch
        cfg.walk(0.0, arena.size + 2 * arena.border, ground.contact_margin)
        if arena.ground == "water":  # on the pool's floor
            x, y, z = cfg.scene.robot.init_state.pos
            cfg.scene.robot.init_state.pos = (x, y, z - arena.depth)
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
