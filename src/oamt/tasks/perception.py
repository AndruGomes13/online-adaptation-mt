"""Perceptive policies: a height map around the robot, in its own `perception` observation group.

The heights come from lookups in a static height map of the ground (`oamt.terrain.heightmap`), with the grounds that
change at runtime read on top of it (the soil's carved surface), rather than from a ray caster: Isaac Lab's ray
casters see neither the soil's Newton height fields nor their carving, and on Newton they also hit the robot.
The `policy` group stays as the blind policies have it, so blind runs and their checkpoints are unaffected.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_yaw
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from oamt.grounds.base import started_grounds
from oamt.terrain.heightmap import HeightMap, rasterize, static_boxes
from oamt.terrain.mixed import MixedTerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

# Isaac Lab's rough-task height scan: a yaw-aligned 1.6 x 1.0 m grid at 0.1 m (17 x 11 = 187 points)
GRID_SIZE = (1.6, 1.0)  # [m] along the body's heading and across it
GRID_RESOLUTION = 0.1  # [m]
HEIGHT_OFFSET = 0.5  # [m] subtracted, as Isaac Lab's `height_scan`


def grid_points(size: tuple[float, float], res: float, device: str | torch.device) -> torch.Tensor:
    """(points, 3) offsets in the yaw frame, x fastest, as Isaac Lab's `GridPatternCfg` orders them."""
    x = torch.arange(-size[0] / 2, size[0] / 2 + 1.0e-9, res, device=device)
    y = torch.arange(-size[1] / 2, size[1] / 2 + 1.0e-9, res, device=device)
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([gx.flatten(), gy.flatten(), torch.zeros_like(gx.flatten())], dim=-1)


def ground_height_map(env: ManagerBasedEnv) -> HeightMap:
    """The static ground of `env`: its generator terrain, level ground, or the boxes every env builds alike."""
    terrain = env.scene.terrain
    if isinstance(terrain, MixedTerrainImporter):
        return rasterize(terrain.surface_meshes, env.device)
    if terrain is not None:
        if terrain.cfg.terrain_type == "plane":
            return HeightMap.flat(env.device)
        raise NotImplementedError(f"no height map of a {type(terrain).__name__} ground yet")
    boxes = static_boxes(env.cfg.scene)
    if not boxes:
        raise ValueError("the env has neither a terrain nor static boxes to map")
    return rasterize(boxes, env.device, env_frame=True)


class height_map(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """Heights of the ground on a yaw-aligned grid around a body: body z - ground z - `offset`, per point.

    The live grounds (`Runtime.surface_at`) override the static map where they lie, so a policy sees the snow's
    surface and its prints rather than the pit floor under them.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        asset_cfg = cast(SceneEntityCfg, cfg.params["asset_cfg"])
        self.robot = cast(Articulation, env.scene[asset_cfg.name])
        self.body = self.robot.find_bodies(asset_cfg.body_names)[0][0]
        params = cfg.params
        self.points = grid_points(
            params.get("size", GRID_SIZE), params.get("resolution", GRID_RESOLUTION), env.device
        )
        self.map = ground_height_map(env)

    def ground(self, xy_w: torch.Tensor) -> torch.Tensor:
        """Ground heights [m, world frame] at world points `xy_w` (envs, points, 2)."""
        origins = self._env.scene.env_origins[:, None, :2]
        xy_env = xy_w - origins
        z_origin = self._env.scene.env_origins[:, None, 2]
        z = self.map.query(xy_env if self.map.env_frame else xy_w)
        if self.map.env_frame:
            z = z + z_origin
        for ground in started_grounds(self._env):
            live = ground.surface_at(xy_env)
            if live is not None:
                z = torch.where(live.isnan(), z, live + z_origin)
        return z

    def __call__(
        self,
        env: ManagerBasedEnv,
        asset_cfg: SceneEntityCfg,
        size: tuple[float, float] = GRID_SIZE,
        resolution: float = GRID_RESOLUTION,
        offset: float = HEIGHT_OFFSET,
    ) -> torch.Tensor:
        pos = self.robot.data.body_pos_w.torch[:, self.body]
        quat = self.robot.data.body_quat_w.torch[:, self.body]
        num_envs, n = pos.shape[0], self.points.shape[0]
        offsets = quat_apply_yaw(
            quat.repeat_interleave(n, dim=0), self.points.repeat(num_envs, 1)
        ).view(num_envs, n, 3)
        points = pos[:, None] + offsets
        return pos[:, None, 2] - self.ground(points[..., :2]) - offset


@configclass
class PerceptionCfg(ObsGroup):
    """The group a perceptive actor adds to `policy`; `add_perception` fills in the body."""

    height_map: ObsTerm | None = None

    def __post_init__(self) -> None:
        self.enable_corruption = True
        self.concatenate_terms = True


def height_map_term(body: str) -> ObsTerm:
    return ObsTerm(
        func=height_map,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=body)},
        noise=Unoise(n_min=-0.1, n_max=0.1),
        clip=(-1.0, 1.0),
    )


def add_perception(cfg: LocomotionVelocityRoughEnvCfg, body: str) -> None:
    """Give `cfg` the `perception` group: the height map around `body`, noisy as the `policy` group is."""
    group = PerceptionCfg()
    group.height_map = height_map_term(body)
    group.enable_corruption = cfg.observations.policy.enable_corruption
    cfg.observations.perception = group  # ty: ignore[missing-attribute]  # the observations take any group
