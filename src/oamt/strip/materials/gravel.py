"""Gravel: loose stones filling the pit, an Isaac Lab rigid-object collection; ovphysx in practice (see PR #11)."""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab_newton.sim.schemas import NewtonCollisionCfg

from oamt.strip.materials.base import Material, MaterialCfg

if TYPE_CHECKING:
    from isaaclab.assets import RigidObjectCollection
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

    from oamt.strip.layout import StripLayout


@dataclass(frozen=True)
class GravelCfg(MaterialCfg):
    fills_pit: ClassVar[bool] = True

    stone: float = 0.05  # [m] nominal edge
    density: float = 2500.0
    friction: float = 0.8
    seed: int = 0

    def configure(
        self, env_cfg: LocomotionVelocityRoughEnvCfg, layout: StripLayout, newton: bool
    ) -> None:
        stones = self.stones(layout, newton)
        # Isaac Lab's clone plan and prim queries compile up to four patterns per object; past the 512 that `re`
        # caches, each is recompiled for every object and the build grows as stones^2 (2.6k stones: >15 min)
        re._MAXCACHE = max(re._MAXCACHE, 4 * len(stones))  # ty: ignore[missing-attribute]  # noqa: SLF001
        setattr(env_cfg.scene, "gravel", RigidObjectCollectionCfg(rigid_objects=stones))  # noqa: B010

    def stones(self, layout: StripLayout, newton: bool) -> dict[str, RigidObjectCfg]:
        """Stones of random size and yaw on a grid, as many layers as fill the pit.

        A cell is wider than a stone's diagonal, so no stone overlaps a neighbour or a wall at any yaw.
        """
        rng = np.random.default_rng(self.seed)
        cell, layer_height = self.stone * 0.95 * 1.5, self.stone * 1.08
        nx, ny = int(layout.pit_length / cell), int(layout.pit_width / cell)
        layers = max(1, round(layout.pit_depth / self.stone))
        material = UsdPhysicsRigidBodyMaterialCfg(
            static_friction=self.friction, dynamic_friction=self.friction
        )
        stones = {}
        for layer, i, j in itertools.product(range(layers), range(nx), range(ny)):
            edge = self.stone * rng.uniform(0.8, 0.95)
            size = (edge, edge * rng.uniform(0.8, 1.0), edge * rng.uniform(0.7, 1.0))
            pos = (
                (i + 0.5) * layout.pit_length / nx,
                -layout.pit_width / 2 + (j + 0.5) * layout.pit_width / ny,
                -layout.pit_depth + (layer + 0.5) * layer_height,
            )
            yaw = rng.uniform(0.0, math.pi)
            spawn = sim_utils.CuboidCfg(
                size=size,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                mass_props=sim_utils.MassPropertiesCfg(density=self.density),
                collision_props=[
                    sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    # Newton's default 0.1 m gap pairs every stone with ~30 neighbours
                    NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.005),
                ],
                physics_material=material,
            )
            if not newton:  # PhysX allows 64K materials; Newton cannot share one outside the env
                spawn.physics_material_path = "/World/Materials/gravel"
            name = f"stone_{len(stones)}"
            stones[name] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Gravel/{name}",
                spawn=spawn,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=pos, rot=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
                ),
            )
        return stones

    def start(self, env: ManagerBasedEnv, layout: StripLayout, newton: bool) -> Material:
        return Gravel(env)


class Gravel(Material):
    def __init__(self, env: ManagerBasedEnv) -> None:
        self.env = env

    def reset(self) -> None:
        gravel = cast("RigidObjectCollection", self.env.scene["gravel"])
        pose = gravel.data.default_body_pose.torch.clone()
        pose[..., :3] += self.env.scene.env_origins[:, None]
        gravel.write_body_pose_to_sim_index(body_poses=pose)
        gravel.write_body_velocity_to_sim_index(body_velocities=torch.zeros_like(pose[..., :6]))
