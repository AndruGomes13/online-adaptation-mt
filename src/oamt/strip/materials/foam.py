"""Foam: the flush pit floor with compliant contact, an underdamped spring that gives some energy back.

A height field cannot do this: it would follow the load a step late.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg

from oamt.strip.materials.base import PIT_FLOOR, Material, MaterialCfg, set_pit_floor
from oamt.terrain.tiles import tile_material

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

    from oamt.strip.layout import StripLayout


@dataclass(frozen=True)
class FoamCfg(MaterialCfg):
    """Damping ratio ~0.25 for a 12 kg share of the robot on one foot."""

    flush: ClassVar[bool] = True

    stiffness: float = 3.0e3  # [N/m] per contact
    damping: float = 100.0  # [N s/m]
    friction: float = 0.9
    color: tuple[float, float, float] = (0.97, 0.83, 0.55)

    def configure(
        self, env_cfg: LocomotionVelocityRoughEnvCfg, layout: StripLayout, newton: bool
    ) -> None:
        friction = RigidBodyMaterialBaseCfg(
            static_friction=self.friction, dynamic_friction=self.friction
        )
        set_pit_floor(env_cfg, tile_material(friction, self.stiffness, self.damping), self.color)

    def start(self, env: ManagerBasedEnv, layout: StripLayout, newton: bool) -> Material:
        if newton:
            from oamt.terrain.mujoco_contacts import soft_shapes_like_physx  # noqa: PLC0415

            soft_shapes_like_physx(PIT_FLOOR)
        return Material()
