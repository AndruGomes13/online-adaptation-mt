"""Ice: a slab filling the patch, with a low friction that wins over the feet's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from isaaclab.sim.spawners.materials import (
    RigidBodyMaterialFragment,
    UsdPhysicsRigidBodyMaterialCfg,
)
from isaaclab_physx.sim.spawners.materials import PhysxMaterialCfg

from oamt.grounds.base import GroundCfg, Runtime, add_slab, on_newton, require_flat_floor
from oamt.grounds.patch import Patch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg


@dataclass(frozen=True)
class IceCfg(GroundCfg):
    friction: float = 0.1
    color: tuple[float, float, float] = (0.78, 0.9, 0.98)

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch) -> None:
        require_flat_floor(self, patch)  # the slab fills the patch
        material: list[RigidBodyMaterialFragment] = [
            UsdPhysicsRigidBodyMaterialCfg(
                static_friction=self.friction, dynamic_friction=self.friction
            ),
            PhysxMaterialCfg(friction_combine_mode="min"),
        ]
        add_slab(env_cfg, f"{patch.name}_ice", patch, self.contact_margin, material, self.color)

    def start(self, env: ManagerBasedEnv, patch: Patch) -> Runtime:
        if on_newton(env.cfg):  # MuJoCo takes the larger friction unless the slab has priority
            from oamt.terrain.mujoco_contacts import slippery_shapes_like_physx  # noqa: PLC0415

            slippery_shapes_like_physx(f"/{patch.name}_ice/")
        return Runtime()
