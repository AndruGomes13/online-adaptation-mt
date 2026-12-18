"""Perceptive policies: a height map around the robot, in its own `perception` observation group.

The heights come from lookups in a static height map of the ground (`oamt.terrain.heightmap`), with the grounds that
change at runtime read on top of it (the soil's carved surface, the gravel's stones, the sand's rest surface), rather
than from a ray caster: Isaac Lab's ray casters see neither the soil's Newton height fields nor their carving, and on
Newton they also hit the robot.
The `policy` group stays as the blind policies have it, so blind runs and their checkpoints are unaffected.
"""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.sensors import patterns
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_yaw
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_tasks.core.velocity.mdp.symmetry import anymal
from tensordict import TensorDict

from oamt.grounds.base import started_grounds
from oamt.tasks import symmetry
from oamt.terrain.heightmap import HeightMap, rasterize, static_boxes
from oamt.terrain.rough import RoughTerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

# Isaac Lab's rough-task height scan: a yaw-aligned 1.6 x 1.0 m grid at 0.1 m (17 x 11 = 187 points)
GRID_SIZE = (1.6, 1.0)  # [m] along the body's heading and across it
GRID_RESOLUTION = 0.1  # [m]
HEIGHT_OFFSET = 0.5  # [m] subtracted, as Isaac Lab's `height_scan`
# across the heading; x runs fastest (`grid_points`)
_GRID_ROWS = round(GRID_SIZE[1] / GRID_RESOLUTION) + 1
PERCEPTIVE_OBS_GROUPS = {"actor": ["policy", "perception"], "critic": ["policy", "perception"]}


def grid_points(device: str) -> torch.Tensor:
    """(points, 3) offsets in the yaw frame: Isaac Lab's height-scan pattern, x fastest."""
    pattern = patterns.GridPatternCfg(resolution=GRID_RESOLUTION, size=GRID_SIZE)
    return patterns.grid_pattern(pattern, device)[0]


def ground_height_map(env: ManagerBasedEnv) -> HeightMap:
    """The static ground of `env`: the rough terrain, the blocks, or the boxes every env builds alike."""
    terrain = env.scene.terrain
    meshes = getattr(terrain, "surface_meshes", None)
    if meshes is not None:
        return rasterize(meshes, env.device)
    boxes = static_boxes(env.cfg.scene) if terrain is None else []
    if not boxes:
        raise NotImplementedError(f"no height map of this env's ground ({type(terrain).__name__})")
    return rasterize(boxes, env.device, env_frame=True)


class height_map(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """Heights of the ground on a yaw-aligned grid around a body: body z - ground z - `HEIGHT_OFFSET`, per point.

    The live grounds (`Runtime.surface_at`) override the static map where they lie, so a policy sees the snow's
    surface and its prints rather than the pit floor under them.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        asset_cfg = cast(SceneEntityCfg, cfg.params["asset_cfg"])
        self.robot = cast(Articulation, env.scene[asset_cfg.name])
        self.body = self.robot.find_bodies(asset_cfg.body_names)[0][0]
        self.points = grid_points(env.device)
        self.map = ground_height_map(env)

    def ground(self, xy_w: torch.Tensor) -> torch.Tensor:
        """Ground heights [m, world frame] at world points `xy_w` (envs, points, 2)."""
        origins = self._env.scene.env_origins[:, None]
        xy_env = xy_w - origins[..., :2]
        z = self.map.query(xy_env) + origins[..., 2] if self.map.env_frame else self.map.query(xy_w)
        for ground in started_grounds(self._env):
            live = ground.surface_at(xy_env)
            if live is not None:
                z = torch.where(live.isnan(), z, live + origins[..., 2])
        return z

    def __call__(self, env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        pos = self.robot.data.body_pos_w.torch[:, self.body]
        quat = self.robot.data.body_quat_w.torch[:, self.body]
        num_envs, n = pos.shape[0], self.points.shape[0]
        offsets = quat_apply_yaw(
            quat.repeat_interleave(n, dim=0), self.points.repeat(num_envs, 1)
        ).view(num_envs, n, 3)
        points = pos[:, None] + offsets
        return pos[:, None, 2] - self.ground(points[..., :2]) - HEIGHT_OFFSET


@configclass
class PerceptionCfg(ObsGroup):
    height_map: ObsTerm = MISSING


def add_perception(cfg: LocomotionVelocityRoughEnvCfg, body: str) -> None:
    """Give `cfg` the `perception` group: the height map around `body`, noisy as the `policy` group is."""
    terrain = cfg.scene.terrain
    # the strip sets the terrain to None
    if terrain is not None and terrain.terrain_type == "generator":  # ty: ignore[redundant-condition-strict]
        terrain.class_type = RoughTerrainImporter  # keeps the meshes the height map reads
    cfg.observations.perception = PerceptionCfg(  # ty: ignore[missing-attribute]  # the observations take any group
        height_map=ObsTerm(
            func=height_map,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=body)},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        ),
        enable_corruption=cfg.observations.policy.enable_corruption,
    )


def perception_term(env: ManagerBasedRLEnv) -> height_map | None:
    """The env's `perception` height-map term, if it has the group."""
    manager = env.observation_manager
    if "perception" not in manager.active_terms:
        return None
    names = manager.active_terms["perception"]
    cfgs = manager._group_obs_term_cfgs["perception"]  # noqa: SLF001  # no public lookup of a class term
    return cast(height_map, cfgs[names.index("height_map")].func)


def _flip_height_map(
    obs: TensorDict | None, obs_aug: TensorDict | None, flips: list[tuple[int, ...]]
) -> None:
    """Flip the height map of each mirrored copy: dim 1 (y) left-right, dim 2 (x) front-back."""
    if obs is None or obs_aug is None or "perception" not in obs:
        return
    n = obs.batch_size[0]
    grid = obs["perception"].view(n, _GRID_ROWS, -1)
    for k, dims in enumerate(flips, start=1):
        obs_aug["perception"][k * n : (k + 1) * n] = grid.flip(dims).flatten(1)


@torch.no_grad()
def anymal_symmetric_states(
    env: ManagerBasedRLEnv, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Isaac Lab's ANYmal mirrors (left-right, front-back, both), the height map flipped in each."""
    obs_aug, actions_aug = anymal.compute_symmetric_states(env, obs, actions)
    _flip_height_map(obs, obs_aug, [(1,), (2,), (1, 2)])
    return obs_aug, actions_aug


@torch.no_grad()
def g1_symmetric_states(
    env: ManagerBasedRLEnv, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """The G1's left-right mirror (`oamt.tasks.symmetry`), the height map flipped with it."""
    obs_aug, actions_aug = symmetry.compute_symmetric_states(env, obs, actions)
    _flip_height_map(obs, obs_aug, [(1,)])
    return obs_aug, actions_aug
