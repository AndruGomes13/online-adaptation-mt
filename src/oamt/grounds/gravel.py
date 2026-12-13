"""Gravel: loose stones scattered on a hard floor in a walled bed, an Isaac Lab rigid-object collection.

The floor carries the robot; the stones roll and slide under the feet. PhysX only: MuJoCo Warp drops stone contacts
past its buffers, after which the stones blow up, and runs about 7x slower.
"""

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
from isaaclab.utils.math import quat_apply_inverse

from oamt.grounds.base import GroundCfg, Runtime, add_walls, on_newton, require_flat_floor
from oamt.grounds.patch import Patch

if TYPE_CHECKING:
    from isaaclab.assets import RigidObjectCollection
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg


@dataclass(frozen=True)
class GravelCfg(GroundCfg):
    stands_on_floor: ClassVar[bool] = True  # on stones at most one `stone` tall
    stone: float = 0.05  # [m] nominal edge
    cover: float = 0.5  # share of the grid cells that hold a stone
    density: float = 2500.0
    friction: float = 0.8
    seed: int = 0
    # one shared (PhysX allows 64K materials); oamt-render gives each stone its own
    material_path: str = "/World/Materials/gravel"

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch) -> None:
        require_flat_floor(self, patch)
        if on_newton(env_cfg):
            raise ValueError(
                "gravel runs on PhysX: MuJoCo Warp drops stone contacts, then the stones blow up"
            )
        add_walls(env_cfg, f"{patch.name}_bed", patch, self.contact_margin)
        stones = self.stones(patch)
        # Isaac Lab's clone plan and prim queries compile up to four patterns per object; past the 512 that `re`
        # caches, each is recompiled for every object and the build grows as stones^2 (2.6k stones: >15 min)
        re._MAXCACHE = max(re._MAXCACHE, 4 * len(stones))  # ty: ignore[missing-attribute]  # noqa: SLF001
        setattr(
            env_cfg.scene, f"{patch.name}_gravel", RigidObjectCollectionCfg(rigid_objects=stones)
        )

    def stones(self, patch: Patch) -> dict[str, RigidObjectCfg]:
        """One layer of stones of random size and yaw resting on the patch's floor, in a random `cover` of a grid.

        A cell is wider than a stone's diagonal, so no stone overlaps a neighbour or a wall at any yaw; the patch
        must be at least a stone deep, so no stone sticks out above the surface.
        """
        rng = np.random.default_rng(self.seed)
        largest = 0.95 * self.stone  # the longest edge a stone draws
        if patch.depth < largest:
            raise ValueError(
                f"the patch is {patch.depth} m deep, shallower than a {largest:.3f} m stone"
            )
        cell = largest * 1.5
        nx, ny = int(patch.length / cell), int(patch.width / cell)
        (x0, y0, _), _ = patch.bounds
        material = UsdPhysicsRigidBodyMaterialCfg(
            static_friction=self.friction, dynamic_friction=self.friction
        )
        stones = {}
        for i, j in itertools.product(range(nx), range(ny)):
            if rng.random() >= self.cover:
                continue
            edge = self.stone * rng.uniform(0.8, 0.95)
            size = (edge, edge * rng.uniform(0.8, 1.0), edge * rng.uniform(0.7, 1.0))
            pos = (
                x0 + (i + 0.5) * patch.length / nx,
                y0 + (j + 0.5) * patch.width / ny,
                patch.z - patch.depth + size[2] / 2 + 0.001,  # 1 mm above the floor
            )
            yaw = rng.uniform(0.0, math.pi)
            spawn = sim_utils.CuboidCfg(
                size=size,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                mass_props=[sim_utils.MassCfg(density=self.density)],
                collision_props=[sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)],
                physics_material=material,
                physics_material_path=self.material_path,
            )
            name = f"stone_{len(stones)}"
            stones[name] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{patch.name}_gravel/{name}",
                spawn=spawn,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=pos, rot=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
                ),
            )
        return stones

    def start(self, env: ManagerBasedEnv, patch: Patch) -> Runtime:
        return Gravel(env, f"{patch.name}_gravel")


class Gravel(Runtime):
    def __init__(self, env: ManagerBasedEnv, name: str) -> None:
        self.env, self.name = env, name
        gravel = cast("RigidObjectCollection", env.scene[name])
        sizes = [
            cast(sim_utils.CuboidCfg, gravel.cfg.rigid_objects[stone].spawn).size
            for stone in gravel.body_names
        ]
        self.half = torch.tensor(sizes, device=env.device) / 2  # (stones, 3)

    def surface_at(self, xy: torch.Tensor) -> torch.Tensor:
        """The stones' tops [m, env frame] at `xy` (envs, points, 2), NaN between stones.

        A ray straight down from above each stone, against the stone's box at its current pose (slab test).
        """
        pose = cast("RigidObjectCollection", self.env.scene[self.name]).data.body_pose_w.torch
        center = pose[..., :3] - self.env.scene.env_origins[:, None]
        center = center[:, None]  # (envs, 1, stones, 3)
        quat = pose[:, None, :, 3:]
        above = self.half.norm(dim=-1)  # the ray starts this far above the centre, over any tilt
        offset = xy[:, :, None] - center[..., :2]  # (envs, points, stones, 2)
        start = torch.cat([offset, above[:, None].expand_as(offset[..., :1])], -1)
        down = torch.tensor([0.0, 0.0, -1.0], device=xy.device)
        origin, direction = quat_apply_inverse(quat, start), quat_apply_inverse(quat, down)
        direction = torch.where(direction.abs() < 1e-9, 1e-9, direction)
        t1, t2 = (-self.half - origin) / direction, (self.half - origin) / direction
        near = torch.minimum(t1, t2).amax(-1)
        hit = near <= torch.maximum(t1, t2).amin(-1)
        top = torch.where(hit, center[..., 2] + above - near, -torch.inf).amax(-1)
        return torch.where(top.isinf(), torch.nan, top)

    def reset(self, env_ids: torch.Tensor) -> None:
        gravel = cast("RigidObjectCollection", self.env.scene[self.name])
        pose = gravel.data.default_body_pose.torch[env_ids].clone()
        pose[..., :3] += self.env.scene.env_origins[env_ids, None]
        gravel.write_body_pose_to_sim_index(body_poses=pose, env_ids=env_ids)
        velocity = torch.zeros_like(pose[..., :6])
        gravel.write_body_velocity_to_sim_index(body_velocities=velocity, env_ids=env_ids)
