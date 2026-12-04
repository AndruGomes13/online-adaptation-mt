"""Water: a walled pool filling the patch; buoyancy and quadratic drag on the robot's bodies, no free surface.

Each body is a sphere of its mass over `body_density`, its submerged share linear in its depth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from oamt.grounds.base import GroundCfg, Runtime, WorldHook, add_container, at, push, require_box
from oamt.grounds.patch import Patch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from newton import ModelBuilder

GRAVITY = 9.81


@dataclass(frozen=True)
class WaterCfg(GroundCfg):
    stands_on_floor: ClassVar[bool] = True

    level: float = -0.02  # [m] of the water's surface, relative to the ground's
    density: float = 1000.0
    drag_coef: float = 1.0
    body_density: float = 1000.0

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch, newton: bool) -> None:
        require_box(self, patch, sloped_floor=True)
        add_container(env_cfg, "WaterPool", patch, self.contact_margin)

    def world_hook(self, patch: Patch) -> WorldHook:
        """The water's volume, for show; on other backends the water acts all the same."""

        def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
            import newton  # noqa: PLC0415

            depth, (cx, cy) = patch.depth + self.level, patch.center
            builder.add_shape_box(
                -1,
                xform=at(pos[0] + cx, pos[1] + cy, pos[2] + patch.z + self.level - depth / 2),
                hx=patch.length / 2,
                hy=patch.width / 2,
                hz=depth / 2,
                cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False),
                color=(0.45, 0.65, 0.9),
            )

        return hook

    def start(self, env: ManagerBasedEnv, patch: Patch, newton: bool) -> Runtime:
        return Water(env, patch, self)


class Water(Runtime):
    def __init__(self, env: ManagerBasedEnv, patch: Patch, cfg: WaterCfg) -> None:
        self.env, self.patch, self.cfg = env, patch, cfg
        self.robot = env.scene["robot"]
        self.volume = self.robot.data.body_mass.torch / cfg.body_density  # (envs, bodies)
        self.radius = (3.0 * self.volume / (4.0 * math.pi)) ** (1.0 / 3.0)

    def reset(self) -> None:
        push(self.robot, torch.zeros_like(self.robot.data.body_com_pos_w.torch))

    def update(self) -> None:
        cfg, r = self.cfg, self.radius
        pos = self.robot.data.body_com_pos_w.torch - self.env.scene.env_origins[:, None]
        vel = self.robot.data.body_com_lin_vel_w.torch
        surface = self.patch.z + cfg.level
        share = ((surface - (pos[..., 2] - r)) / (2.0 * r)).clamp(0.0, 1.0)
        share = share * self.patch.contains(pos)
        force = -0.5 * cfg.density * cfg.drag_coef * (math.pi * r**2 * share)[..., None]
        force = force * vel.norm(dim=-1, keepdim=True) * vel
        force[..., 2] += cfg.density * GRAVITY * self.volume * share
        push(self.robot, force)
