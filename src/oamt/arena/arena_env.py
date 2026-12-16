"""The arena task's env: builds the frame and the ground of `Arena.arena`."""

from __future__ import annotations

from dataclasses import replace

from isaaclab.envs import ManagerBasedRLEnv

from oamt.arena.env import Arena, push_robot
from oamt.grounds.base import immovable_apart, newton_hooks, on_newton
from oamt.sand.mpm import kinematic_box_cfg
from oamt.strip.layout import PITS
from oamt.strip.scene import ground_cfg

SLAB_ROBOT_FRICTION = 1.2  # of the robot on a slab of chosen friction, unless the slab's is higher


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
        if arena.friction is not None:
            if arena.ground != "ice":
                raise ValueError(f"only the ice takes another friction, not {arena.ground}")
            ground = replace(ground, friction=arena.friction)
            # PhysX takes the lower friction of the two shapes: the robot's, on every body, must not cap the slab's
            robot = cfg.events.physics_material.params
            friction = max(SLAB_ROBOT_FRICTION, arena.friction)
            robot["static_friction_range"] = robot["dynamic_friction_range"] = (friction, friction)
        if arena.push > 0.0:
            cfg.events.push_robot = push_robot(arena.push)
        cfg.walk(0.0, arena.size + 2 * arena.border, ground.contact_margin)
        drop = arena.depth if arena.ground == "water" else 0.0  # onto the pool's floor
        cfg.events.reset_base.params["pose_range"] = {
            "yaw": arena.yaw,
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
