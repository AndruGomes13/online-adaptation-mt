"""Sand: implicit-MPM sand filling the patch, two-way coupled to the robot (Newton; see `oamt.sand.mpm`)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar, cast

import torch
from isaaclab.assets import ArticulationCfg, RigidObjectCfg

from oamt.grounds.base import GroundCfg, Runtime, add_container
from oamt.grounds.patch import Patch
from oamt.sand.mpm import (
    PARTICLES_PER_AXIS,
    SAND_NAME,
    SandCfg,
    add_sand,
    reset_sand_solver,
    sand_diverged,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData


@dataclass(frozen=True)
class MPMSandCfg(GroundCfg):
    """Envs share one MPM grid, so a blow-up in one grows the grid until the GPU runs out: run one env."""

    newton_only: ClassVar[bool] = True

    voxel_size: float = SandCfg.voxel_size  # [m] MPM grid voxel
    friction: float = SandCfg.friction  # internal friction coefficient
    density: float = SandCfg.density  # [kg/m^3]
    edge: float = 0.0  # [m] the surface slopes down to the floor over this distance from the sides: a pile, unwalled

    def block(self, patch: Patch) -> SandCfg:
        """The patch's box; `add` keeps the particles between its floor and surface profiles."""
        return SandCfg(*patch.bounds, self.voxel_size, self.friction, self.density)

    @property
    def contact_margin(self) -> float:
        return self.voxel_size / PARTICLES_PER_AXIS

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch, newton: bool) -> None:
        add_container(env_cfg, "SandBox", patch, self.contact_margin, walls=self.edge == 0.0)
        bodies = rigid_bodies(env_cfg.scene)
        mask = partial(patch.inside, edge=self.edge)
        add_sand(env_cfg.scene, env_cfg.sim, self.block(patch), bodies, mask)

    def start(self, env: ManagerBasedEnv, patch: Patch, newton: bool) -> Runtime:
        return Sand(env)


def rigid_bodies(scene: InteractiveSceneCfg) -> list[str]:
    """Prim path regexes of the articulations and rigid objects in `scene`, which the sand must all couple to."""
    return [
        cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_.*")
        for cfg in vars(scene).values()
        if isinstance(cfg, ArticulationCfg | RigidObjectCfg)
    ]


SAND = MPMSandCfg()
FIRM_SAND = MPMSandCfg(friction=0.9)
SAND_PILE = MPMSandCfg(
    friction=0.9, edge=0.3
)  # for a raised patch: 18 deg sides at 10 cm, well under repose


class Sand(Runtime):
    def __init__(self, env: ManagerBasedEnv) -> None:
        self.particles = cast("MPMObjectData", env.scene.deformable_objects[SAND_NAME].data)

    def reset(self) -> None:
        reset_sand_solver()

    def diverged(self) -> torch.Tensor:
        return sand_diverged(
            self.particles.particle_pos_w.torch, self.particles.particle_vel_w.torch
        )
