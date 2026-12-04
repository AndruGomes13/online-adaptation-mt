"""Ice: a slab filling the patch, with a low friction that wins over the feet's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from isaaclab.sim.spawners.materials import (
    RigidBodyMaterialFragment,
    UsdPhysicsRigidBodyMaterialCfg,
)
from isaaclab_physx.sim.spawners.materials import PhysxMaterialCfg

from oamt.materials.base import Material, MaterialCfg, add_slab
from oamt.materials.patch import Patch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg

PRIM = "IceSlab"
LABEL = rf"/{PRIM}/"  # Newton shape labels of the slab


@dataclass(frozen=True)
class IceCfg(MaterialCfg):
    fills_pit: ClassVar[bool] = True

    friction: float = 0.1
    color: tuple[float, float, float] = (0.78, 0.9, 0.98)

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch, newton: bool) -> None:
        material: list[RigidBodyMaterialFragment] = [
            UsdPhysicsRigidBodyMaterialCfg(
                static_friction=self.friction, dynamic_friction=self.friction
            ),
            PhysxMaterialCfg(friction_combine_mode="min"),
        ]
        add_slab(env_cfg, PRIM, patch, self.contact_margin, material, self.color)

    def start(self, env: ManagerBasedEnv, patch: Patch, newton: bool) -> Material:
        if newton:  # MuJoCo takes the larger friction unless the slab has priority
            from oamt.terrain.mujoco_contacts import prioritize_shapes  # noqa: PLC0415

            prioritize_shapes(LABEL)
        return Material()
