"""Foam: a slab filling the patch with compliant contact, an underdamped spring that gives some energy back.

A height field cannot do this: it would follow the load a step late.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg

from oamt.materials.base import Material, MaterialCfg, add_slab
from oamt.materials.patch import Patch
from oamt.terrain.tiles import tile_material

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg

PRIM = "FoamSlab"
LABEL = rf"/{PRIM}/"  # Newton shape labels of the slab


@dataclass(frozen=True)
class FoamCfg(MaterialCfg):
    """Damping ratio ~0.25 for a 12 kg share of the robot on one foot."""

    fills_pit: ClassVar[bool] = True

    stiffness: float = 3.0e3  # [N/m] per contact
    damping: float = 100.0  # [N s/m]
    friction: float = 0.9
    color: tuple[float, float, float] = (0.97, 0.83, 0.55)

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch, newton: bool) -> None:
        friction = RigidBodyMaterialBaseCfg(
            static_friction=self.friction, dynamic_friction=self.friction
        )
        material = tile_material(friction, self.stiffness, self.damping)
        add_slab(env_cfg, PRIM, patch, self.contact_margin, material, self.color)

    def start(self, env: ManagerBasedEnv, patch: Patch, newton: bool) -> Material:
        if newton:
            from oamt.terrain.mujoco_contacts import soft_shapes_like_physx  # noqa: PLC0415

            soft_shapes_like_physx(LABEL, required=True)
        return Material()
