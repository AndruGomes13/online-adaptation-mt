"""Balance boards filling the patch side by side, each on a limited, sprung hinge along x (Newton)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from oamt.grounds.base import (
    HINGE,
    GroundCfg,
    Hinges,
    Runtime,
    WorldHook,
    add_container,
    at,
    require_flat_floor,
)
from oamt.grounds.patch import Patch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from newton import ModelBuilder


@dataclass(frozen=True)
class BoardsCfg(GroundCfg):
    newton_only: ClassVar[bool] = True

    count: int = 4
    gap: float = 0.03  # [m] between boards and to the patch's sides
    max_angle: float = 14.0  # [deg]
    stiffness: float = 10.0  # [N m / rad]
    damping: float = 3.0  # [N m s / rad]
    thickness: float = 0.04
    density: float = 600.0

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch, newton: bool) -> None:
        require_flat_floor(self, patch)
        add_container(env_cfg, "BoardsBed", patch, self.contact_margin)

    def world_hook(self, patch: Patch) -> WorldHook:
        """The boards, level and flush with the surface at rest."""
        length = (patch.length - (self.count + 1) * self.gap) / self.count
        half = (length / 2, patch.width / 2 - self.gap, self.thickness / 2)
        lim = math.radians(self.max_angle)
        swing = half[1] * math.sin(lim) + self.thickness
        if swing > patch.depth:
            raise ValueError(
                f"the boards swing {swing:.3f} m below the surface; the patch is {patch.depth} m deep"
            )

        def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
            import newton  # noqa: PLC0415

            shape = newton.ModelBuilder.ShapeConfig(density=self.density, mu=1.0)
            for i in range(self.count):
                x = pos[0] + patch.x + self.gap + length / 2 + i * (length + self.gap)
                center = at(x, pos[1] + patch.y, pos[2] + patch.z - half[2])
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

    def start(self, env: ManagerBasedEnv, patch: Patch, newton: bool) -> Runtime:
        return Hinges(env)
