"""Balance boards filling the pit side by side, each on a limited, sprung hinge along x (Newton)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from oamt.strip.materials.base import HINGE, Hinges, Material, MaterialCfg, WorldHook, at

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from newton import ModelBuilder

    from oamt.strip.layout import StripLayout


@dataclass(frozen=True)
class BoardsCfg(MaterialCfg):
    fills_pit: ClassVar[bool] = True
    newton_only: ClassVar[bool] = True

    count: int = 4
    gap: float = 0.03  # [m] between boards and to the pit walls
    max_angle: float = 14.0  # [deg]
    stiffness: float = 10.0  # [N m / rad]
    damping: float = 3.0  # [N m s / rad]
    thickness: float = 0.04
    density: float = 600.0

    def world_hook(self, layout: StripLayout) -> WorldHook:
        """The boards, level and flush with the runways at rest."""
        length = (layout.pit_length - (self.count + 1) * self.gap) / self.count
        half = (length / 2, layout.pit_width / 2 - self.gap, self.thickness / 2)
        lim = math.radians(self.max_angle)
        swing = half[1] * math.sin(lim) + self.thickness
        if swing > layout.pit_depth:
            raise ValueError(
                f"the boards swing {swing:.3f} m below the runways; the pit is {layout.pit_depth} m deep"
            )

        def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
            import newton  # noqa: PLC0415

            shape = newton.ModelBuilder.ShapeConfig(density=self.density, mu=1.0)
            for i in range(self.count):
                x = pos[0] + self.gap + length / 2 + i * (length + self.gap)
                center = at(x, pos[1], pos[2] - half[2])
                body = builder.add_link(xform=center, label=f"board_{i}")
                builder.add_shape_box(
                    body, hx=half[0], hy=half[1], hz=half[2], cfg=shape, color=(0.86, 0.66, 0.42)
                )
                joint = builder.add_joint_revolute(
                    -1,
                    body,
                    parent_xform=center,
                    axis=(1.0, 0.0, 0.0),
                    target_ke=self.stiffness,  # a drive to 0 rad is the spring
                    target_kd=self.damping,
                    limit_lower=-lim,
                    limit_upper=lim,
                    armature=0.01,
                    label=f"board_{i}_{HINGE}",
                )
                builder.add_articulation([joint])

        return hook

    def start(self, env: ManagerBasedEnv, layout: StripLayout, newton: bool) -> Material:
        return Hinges(env)
