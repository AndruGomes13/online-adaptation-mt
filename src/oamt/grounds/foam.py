"""Foam: a slab filling the patch with compliant contact, an underdamped spring that gives some energy back.

A height field cannot do this: it would follow the load a step late.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg

from oamt.grounds.base import GroundCfg, Runtime, add_slab, on_newton, require_flat_floor
from oamt.grounds.patch import Patch
from oamt.terrain.blocks import compliant_material

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg


@dataclass(frozen=True)
class FoamCfg(GroundCfg):
    """Damping ratio ~0.25 for a 12 kg share of the robot on one foot."""

    stiffness: float = 3.0e3  # [N/m] per contact
    damping: float = 100.0  # [N s/m]
    friction: float = 0.9
    color: tuple[float, float, float] = (0.97, 0.83, 0.55)

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch) -> None:
        require_flat_floor(self, patch)  # the slab fills the patch
        friction = RigidBodyMaterialBaseCfg(
            static_friction=self.friction, dynamic_friction=self.friction
        )
        material = compliant_material(friction, self.stiffness, self.damping)
        # 1 m deep, through the floor: a foot sunk past half a slab's depth would be pushed out of its bottom
        slab = replace(patch, depth=1.0)
        add_slab(env_cfg, f"{patch.name}_foam", slab, self.contact_margin, material, self.color)

    def start(self, env: ManagerBasedEnv, patch: Patch) -> Runtime:
        if on_newton(env.cfg):
            from oamt.terrain.mujoco_contacts import soft_shapes_like_physx  # noqa: PLC0415

            soft_shapes_like_physx(f"/{patch.name}_foam/", required=True)
        return Runtime()
