"""Sand: implicit-MPM sand filling the pit, two-way coupled to the robot (Newton; see `oamt.sand.mpm`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import torch

from oamt.sand.mpm import (
    PARTICLES_PER_AXIS,
    SAND_NAME,
    SandCfg,
    add_sand,
    reset_sand_solver,
    sand_diverged,
)
from oamt.strip.materials.base import GROUND_PRIMS, ROBOT_PRIMS, Material, MaterialCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

    from oamt.strip.layout import StripLayout


@dataclass(frozen=True)
class MPMSandCfg(MaterialCfg):
    """Envs share one MPM grid, so a blow-up in one grows the grid until the GPU runs out: run one env."""

    newton_only: ClassVar[bool] = True

    voxel_size: float = SandCfg.voxel_size  # [m] MPM grid voxel
    friction: float = SandCfg.friction  # internal friction coefficient
    density: float = SandCfg.density  # [kg/m^3]

    def block(self, layout: StripLayout) -> SandCfg:
        return SandCfg(*layout.sand_region(), self.voxel_size, self.friction, self.density)

    @property
    def contact_margin(self) -> float:
        return self.voxel_size / PARTICLES_PER_AXIS

    def configure(
        self, env_cfg: LocomotionVelocityRoughEnvCfg, layout: StripLayout, newton: bool
    ) -> None:
        bodies = [ROBOT_PRIMS, GROUND_PRIMS]
        add_sand(env_cfg.scene, env_cfg.sim, self.block(layout), bodies, layout.above_floor)

    def start(self, env: ManagerBasedEnv, layout: StripLayout, newton: bool) -> Material:
        return Sand(env)


SAND = MPMSandCfg()
FIRM_SAND = MPMSandCfg(friction=0.9)


class Sand(Material):
    def __init__(self, env: ManagerBasedEnv) -> None:
        self.particles = cast("MPMObjectData", env.scene.deformable_objects[SAND_NAME].data)

    def reset(self) -> None:
        reset_sand_solver()

    def diverged(self) -> torch.Tensor:
        return sand_diverged(
            self.particles.particle_pos_w.torch, self.particles.particle_vel_w.torch
        )
