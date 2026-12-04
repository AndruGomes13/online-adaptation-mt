"""A seesaw: a rigid slab filling the patch, a plank as long as it on a fulcrum on top, its -x end down (Newton)."""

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
    add_slab,
    at,
    require_box,
)
from oamt.grounds.patch import Patch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from newton import ModelBuilder


@dataclass(frozen=True)
class SeesawCfg(GroundCfg):
    newton_only: ClassVar[bool] = True

    width: float = 1.0
    thickness: float = 0.05
    pivot_height: float = 0.12  # [m] of the plank's underside at the hinge, above the surface
    offset: float = 0.05  # [m] of the hinge past the middle (+x), so the plank rests -x end down
    damping: float = 20.0  # [N m s / rad]
    density: float = 600.0

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch, newton: bool) -> None:
        require_box(self, patch)
        add_slab(env_cfg, "SeesawBase", patch, self.contact_margin)

    def world_hook(self, patch: Patch) -> WorldHook:
        """The hinge lies in the plank's mid-plane: below it, the plank would topple away from the ground."""
        half = (patch.length / 2, self.width / 2, self.thickness / 2)
        lim = math.asin(self.pivot_height / (half[0] + self.offset))  # the -x end on the surface

        def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
            import newton  # noqa: PLC0415

            x, y = pos[0] + patch.x + half[0] + self.offset, pos[1] + patch.y
            z = pos[2] + patch.z
            pivot = at(x, y, z + self.pivot_height + half[2])
            body = builder.add_link(xform=pivot, label="seesaw")
            builder.add_shape_box(
                body,
                xform=at(-self.offset, 0.0, 0.0),
                hx=half[0],
                hy=half[1],
                hz=half[2],
                cfg=newton.ModelBuilder.ShapeConfig(density=self.density, mu=1.0),
                color=(0.78, 0.6, 0.38),
            )
            joint = builder.add_joint_revolute(
                -1,
                body,
                parent_xform=pivot,
                axis=(0.0, 1.0, 0.0),  # a positive angle lowers the exit (+x) end
                target_kd=self.damping,
                limit_lower=-lim,
                limit_upper=lim,
                armature=0.01,
                label=f"seesaw_{HINGE}",
            )
            builder.joint_q[builder.joint_q_start[joint]] = -lim
            builder.add_articulation([joint])
            builder.add_shape_box(  # the fulcrum, for show
                -1,
                xform=at(x, y, z + self.pivot_height / 2),
                hx=0.04,
                hy=half[1],
                hz=self.pivot_height / 2,
                cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False),
                color=(0.35, 0.35, 0.38),
            )

        return hook

    def start(self, env: ManagerBasedEnv, patch: Patch, newton: bool) -> Runtime:
        return Hinges(env)
