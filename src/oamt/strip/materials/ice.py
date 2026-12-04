"""Ice: the flush pit floor with a low friction that wins over the feet's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from isaaclab.sim.spawners.materials import (
    RigidBodyMaterialFragment,
    UsdPhysicsRigidBodyMaterialCfg,
)
from isaaclab_physx.sim.spawners.materials import PhysxMaterialCfg

from oamt.strip.materials.base import PIT_FLOOR, Material, MaterialCfg, set_pit_floor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

    from oamt.strip.layout import StripLayout


@dataclass(frozen=True)
class IceCfg(MaterialCfg):
    flush: ClassVar[bool] = True

    friction: float = 0.1
    color: tuple[float, float, float] = (0.78, 0.9, 0.98)

    def configure(
        self, env_cfg: LocomotionVelocityRoughEnvCfg, layout: StripLayout, newton: bool
    ) -> None:
        material: list[RigidBodyMaterialFragment] = [
            UsdPhysicsRigidBodyMaterialCfg(
                static_friction=self.friction, dynamic_friction=self.friction
            ),
            PhysxMaterialCfg(friction_combine_mode="min"),
        ]
        set_pit_floor(env_cfg, material, self.color)

    def start(self, env: ManagerBasedEnv, layout: StripLayout, newton: bool) -> Material:
        if newton:  # MuJoCo takes the larger friction unless the floor has priority
            from oamt.terrain.mujoco_contacts import prioritize_shapes  # noqa: PLC0415

            prioritize_shapes(PIT_FLOOR)
        return Material()
