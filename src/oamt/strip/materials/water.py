"""Water: a pool reached down ramps; buoyancy and quadratic drag on the robot's bodies, no free surface.

Each body is a sphere of its mass over `body_density`, its submerged share linear in its depth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from oamt.strip.materials.base import Material, MaterialCfg, WorldHook, at, over_pit, push

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from newton import ModelBuilder

    from oamt.strip.layout import StripLayout

GRAVITY = 9.81


@dataclass(frozen=True)
class WaterCfg(MaterialCfg):
    level: float = -0.02  # [m] of the surface, relative to the runways
    density: float = 1000.0
    drag_coef: float = 1.0
    body_density: float = 1000.0

    def world_hook(self, layout: StripLayout) -> WorldHook:
        """The water's volume, for show; on other backends the water acts all the same."""

        def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
            import newton  # noqa: PLC0415

            depth = layout.pit_depth + self.level
            builder.add_shape_box(
                -1,
                xform=at(pos[0] + layout.pit_length / 2, pos[1], pos[2] + self.level - depth / 2),
                hx=layout.pit_length / 2,
                hy=layout.pit_width / 2,
                hz=depth / 2,
                cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False),
                color=(0.45, 0.65, 0.9),
            )

        return hook

    def start(self, env: ManagerBasedEnv, layout: StripLayout, newton: bool) -> Material:
        return Water(env, layout, self)


class Water(Material):
    def __init__(self, env: ManagerBasedEnv, layout: StripLayout, cfg: WaterCfg) -> None:
        self.env, self.layout, self.cfg = env, layout, cfg
        self.robot = env.scene["robot"]
        self.volume = self.robot.data.body_mass.torch / cfg.body_density  # (envs, bodies)
        self.radius = (3.0 * self.volume / (4.0 * math.pi)) ** (1.0 / 3.0)

    def reset(self) -> None:
        push(self.robot, torch.zeros_like(self.robot.data.body_com_pos_w.torch))

    def update(self) -> None:
        cfg, r = self.cfg, self.radius
        pos = self.robot.data.body_com_pos_w.torch - self.env.scene.env_origins[:, None]
        vel = self.robot.data.body_com_lin_vel_w.torch
        share = ((cfg.level - (pos[..., 2] - r)) / (2.0 * r)).clamp(0.0, 1.0) * over_pit(
            self.layout, pos
        )
        force = -0.5 * cfg.density * cfg.drag_coef * (math.pi * r**2 * share)[..., None]
        force = force * vel.norm(dim=-1, keepdim=True) * vel
        force[..., 2] += cfg.density * GRAVITY * self.volume * share
        push(self.robot, force)
