"""Sand: implicit-MPM sand filling the patch, two-way coupled to the robot (Newton; see `oamt.sand.mpm`).

The task resets it with `oamt.sand.mdp.reset_sand_history` and checks it with `oamt.sand.mdp.sand_blew_up`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar

import torch
from isaaclab.assets import ArticulationCfg, RigidObjectCfg

from oamt.grounds.base import GroundCfg, Runtime, add_walls, require_standing
from oamt.grounds.patch import Patch
from oamt.sand.mpm import PARTICLES_PER_AXIS, SandCfg, add_sand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from isaaclab.scene import InteractiveSceneCfg


@dataclass(frozen=True)
class MPMSandCfg(GroundCfg):
    newton_only: ClassVar[bool] = True

    voxel_size: float = SandCfg.voxel_size  # [m] MPM grid voxel
    friction: float = SandCfg.friction  # internal friction coefficient
    density: float = SandCfg.density  # [kg/m^3]
    # [m] the surface slopes down to the floor over this distance from the sides: a pile, without walls
    edge: float = 0.0

    def block(self, patch: Patch) -> SandCfg:
        """The patch's box; `add` keeps the particles between its floor and surface profiles."""
        return SandCfg(*patch.bounds, self.voxel_size, self.friction, self.density)

    @property
    def contact_margin(self) -> float:
        return self.voxel_size / PARTICLES_PER_AXIS

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch) -> None:
        if self.edge > 0.0:
            require_standing(self, patch)
        else:
            add_walls(env_cfg, f"{patch.name}_box", patch, self.contact_margin)
        bodies = rigid_bodies(env_cfg.scene)
        mask = partial(patch.inside, edge=self.edge)
        add_sand(env_cfg.scene, env_cfg.sim, self.block(patch), bodies, mask)

    def start(self, env: ManagerBasedEnv, patch: Patch) -> Runtime:
        require_apart(env.scene.env_origins, patch)
        return SandSurface(patch, self.edge)


SAND_GAP = 0.5  # [m] between the sand of neighbouring envs


def require_apart(origins: torch.Tensor, patch: Patch) -> None:
    """Refuse envs whose sand comes closer than `SAND_GAP`: the envs share one MPM grid (`oamt.sand.mpm`)."""
    lower, upper = patch.bounds
    d = (origins[:, None, :2] - origins[None, :, :2]).abs()
    apart = (d[..., 0] >= upper[0] - lower[0] + SAND_GAP) | (
        d[..., 1] >= upper[1] - lower[1] + SAND_GAP
    )
    if not apart.fill_diagonal_(True).all():
        raise ValueError(
            f"The envs' sand patches are less than {SAND_GAP} m apart; raise the env spacing."
        )


class SandSurface(Runtime):
    """The sand's rest surface, for the height map, which sees no particles; it shows no prints."""

    def __init__(self, patch: Patch, edge: float) -> None:
        self.patch, self.edge = patch, edge

    def surface_at(self, xy: torch.Tensor) -> torch.Tensor:
        z = self.patch.sloped_surface(xy[..., 0], xy[..., 1], self.edge)
        return torch.where(self.patch.contains(xy), z, torch.nan)


def rigid_bodies(scene: InteractiveSceneCfg) -> list[str]:
    """Prim path regexes of the articulations and rigid objects in `scene`, which the sand must all couple to."""
    return [
        cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_.*")
        for cfg in vars(scene).values()
        if isinstance(cfg, ArticulationCfg | RigidObjectCfg)
    ]


SAND = MPMSandCfg()
FIRM_SAND = MPMSandCfg(friction=0.9)
# for a raised patch: 18 deg sides at 10 cm, well under the angle of repose
SAND_PILE = MPMSandCfg(friction=0.9, edge=0.3)
