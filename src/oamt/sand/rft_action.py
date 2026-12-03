"""Granular terrain (sand) for PhysX: a virtual sand bed whose 3D-RFT resistive forces act on chosen bodies.

PhysX simulates only the hard ground. Per environment, a flat virtual sand bed lies `depth` above the env origin
(the ground must be a plane). Each listed body is covered with surface elements; the submerged ones receive the
3D-RFT stress, and the summed wrench (about the centre of mass, where the simulator applies external forces) acts
on the body at every physics substep. Unlisted bodies pass through the sand.

Usage: add `sand = RFTSandActionCfg(asset_name="robot", bodies=[RFTBodyCfg(...)])` to the task's actions and use
`reset_root_on_sand` as the root reset event. It is an action term (with no action dimensions) because
`ActionManager.apply_action` runs at every physics substep.
Upstream: robotic_world_model `mbrl/sand/rft_sand.py` (master, #9).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import mdp
from isaaclab.managers import (
    ActionTerm,
    ActionTermCfg,
    EventTermCfg,
    ManagerTermBase,
    SceneEntityCfg,
)
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from oamt.sand import rft3d

if TYPE_CHECKING:  # importing the env classes loads USD, which must wait for Kit on Isaac Sim
    from isaaclab.envs import ManagerBasedEnv


def _uniform(lo: float, hi: float, n: int, device: torch.device | str) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, device=device)


@configclass
class SandBedCfg:
    """Per-env sand bed: depth and material, each drawn uniformly from its range at every reset."""

    # [m] sand above the hard ground (0: hard ground only)
    depth_range: tuple[float, float] = (0.15, 0.15)
    rho_c_range: tuple[float, float] = (1150.0, 1150.0)  # [kg/m^3] critical (packed bulk) density
    mu_int_range: tuple[float, float] = (0.6, 0.6)  # internal friction (~0.5-0.7 for dry sand)
    mu_surf_range: tuple[float, float] = (0.4, 0.4)  # body-grain surface friction


class SandBed:
    """Per-env sand depth, surface height and material."""

    def __init__(self, cfg: SandBedCfg, num_envs: int, device: torch.device | str) -> None:
        self.cfg = cfg
        self.depth = torch.zeros(num_envs, device=device)
        self.surface_z = torch.zeros(num_envs, device=device)  # [m] world sand surface height
        self.xi = torch.zeros(num_envs, device=device)  # [N/m^3] media scaling coefficient
        self.mu_surf = torch.zeros(num_envs, device=device)

    def resample(self, env_ids: torch.Tensor, origins: torch.Tensor) -> None:
        """Draw depth and material for `env_ids`, whose env origins are `origins` [n, 3]."""
        cfg, n, dev = self.cfg, len(env_ids), self.depth.device
        self.depth[env_ids] = _uniform(*cfg.depth_range, n, dev)
        self.surface_z[env_ids] = origins[:, 2] + self.depth[env_ids]
        rho_c, mu_int = _uniform(*cfg.rho_c_range, n, dev), _uniform(*cfg.mu_int_range, n, dev)
        self.xi[env_ids] = cast(torch.Tensor, rft3d.xi_coefficient(rho_c, mu_int))
        self.mu_surf[env_ids] = _uniform(*cfg.mu_surf_range, n, dev)


@configclass
class BoxColliderCfg:
    """Axis-aligned box in the body frame, elements on all six faces."""

    box_min: tuple[float, float, float] = MISSING
    box_max: tuple[float, float, float] = MISSING
    per_face: int = 5  # elements per face edge

    def surface_grid(self) -> rft3d.SurfaceGrid:
        return rft3d.box_surface_grid(self.box_min, self.box_max, self.per_face)


@configclass
class SphereColliderCfg:
    """Sphere at the body origin (e.g. a point foot)."""

    radius: float = MISSING
    num_points: int = 64

    def surface_grid(self) -> rft3d.SurfaceGrid:
        return rft3d.sphere_surface_grid(self.radius, self.num_points)


@configclass
class RFTBodyCfg:
    """Bodies that interact with the sand, all with the same collider shape."""

    body_names: str | list[str] = MISSING
    collider: BoxColliderCfg | SphereColliderCfg = MISSING


class RFTSandAction(ActionTerm):
    """Applies the 3D-RFT wrench of the sand bed to the configured bodies at every physics substep (no actions)."""

    cfg: RFTSandActionCfg
    _asset: Articulation | RigidObject

    def __init__(self, cfg: RFTSandActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        points, normals, areas, elem_body, body_ids = [], [], [], [], []
        for body_cfg in cfg.bodies:
            ids, _ = self._asset.find_bodies(body_cfg.body_names, preserve_order=True)
            if len(ids) == 0:
                raise ValueError(f"No body of '{cfg.asset_name}' matches {body_cfg.body_names}.")
            grid = body_cfg.collider.surface_grid()
            for body_id in ids:
                points.append(grid.points)
                normals.append(grid.normals)
                areas.append(grid.areas)
                elem_body.append(torch.full((len(grid.areas),), len(body_ids), dtype=torch.long))
                body_ids.append(body_id)
        self.points_b = torch.cat(points).to(self.device)
        self.normals_b = torch.cat(normals).to(self.device)
        self.areas = torch.cat(areas).to(self.device)
        self.elem_body = torch.cat(elem_body).to(self.device)
        self.body_ids = torch.tensor(body_ids, device=self.device)
        self._elem_asset_body = self.body_ids[self.elem_body]
        self.bed = SandBed(cfg.bed, self.num_envs, self.device)
        self.bed.resample(
            torch.arange(self.num_envs, device=self.device), self._env.scene.env_origins
        )
        # sand force on each body, mean over the physics substeps of the last env step, world frame [N]
        self.body_force = torch.zeros(self.num_envs, len(body_ids), 3, device=self.device)
        self._raw_actions = torch.zeros(self.num_envs, 0, device=self.device)
        self._substep = 0

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._raw_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._substep = 0

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        self.body_force[slice(None) if env_ids is None else env_ids] = 0.0
        return {}

    def apply_actions(self) -> None:
        force, torque = self.compute_wrench()
        self._substep += 1
        self.body_force += (force - self.body_force) / self._substep
        self._asset.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=force, torques=torque, body_ids=self.body_ids, is_global=True
        )

    def compute_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Sand force and moment about the centre of mass of every body, world frame, each [N, B, 3]."""
        data = self._asset.data
        ids = self._elem_asset_body
        pos, quat = data.body_link_pos_w.torch[:, ids], data.body_link_quat_w.torch[:, ids]
        lin_vel, ang_vel = (
            data.body_link_lin_vel_w.torch[:, ids],
            data.body_link_ang_vel_w.torch[:, ids],
        )
        r_w = quat_apply(quat, self.points_b.expand_as(pos))
        n_w = quat_apply(quat, self.normals_b.expand_as(pos))
        pts = pos + r_w
        vel = lin_vel + torch.linalg.cross(ang_vel, r_w, dim=-1)
        # no masking (avoids a GPU sync): dry elements get zero depth
        bed = self.bed
        depth = (bed.surface_z.unsqueeze(1) - pts[..., 2]).clamp(min=0.0) * (
            bed.depth > 0.0
        ).unsqueeze(1)
        alpha = rft3d.rft_alpha(
            n_w,
            vel,
            bed.xi.unsqueeze(1),
            bed.mu_surf.unsqueeze(1),
            self.cfg.v_eps,
            self.cfg.plastic,
        )
        d_force = alpha * (depth * self.areas).unsqueeze(-1)
        # lever about the CoM by hand: the composer's positions= takes one point per body
        lever = pts - data.body_com_pos_w.torch[:, ids]
        force = torch.zeros_like(self.body_force).index_add_(1, self.elem_body, d_force)
        torque = torch.zeros_like(force).index_add_(
            1, self.elem_body, torch.linalg.cross(lever, d_force, dim=-1)
        )
        return force, torque


@configclass
class RFTSandActionCfg(ActionTermCfg):
    class_type: type = RFTSandAction

    bodies: list[RFTBodyCfg] = MISSING
    bed: SandBedCfg = SandBedCfg()
    v_eps: float = 0.03  # [m/s] static-support velocity, see rft3d
    plastic: bool = True  # no spring-back, see rft3d


# 3D-RFT sand fitted to Newton MPM sand (friction 0.6, density 1600 kg/m^3, voxel 2 cm) with a G1 foot box carrying
# 15-60 kg: the old repo's fit, xi 3.5e6 N/m^3 (rho_c at mu_int 0.6), loss 4.0. This repo's fit of the same data
# lands within 1.5 % on xi (rho_c 3358, mu_surf 0.79, v_eps at its 0.001 bound); mu_surf is not determined (flat
# above 0.4) and v_eps gains little below 0.01. RFT is linear in load where MPM is not, and slides under every push
# where MPM sticks. Reproduce: `oamt-calibrate record <json>` then `oamt-calibrate fit <json>`.
NEWTON_SAND_MU06 = RFTSandActionCfg(
    bed=SandBedCfg(rho_c_range=(3310.0, 3310.0), mu_int_range=(0.6, 0.6), mu_surf_range=(0.8, 0.8)),
    v_eps=0.01,
)


def sand_term(env: ManagerBasedEnv, name: str = "sand") -> RFTSandAction:
    """The sand action term of `env`."""
    return cast(RFTSandAction, env.action_manager.get_term(name))


class reset_root_on_sand(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """Reset event: resample the sand bed, then the uniform root reset from a height raised by the new depth."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._reset_root = mdp.reset_root_state_uniform(cfg, env)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        pose_range: dict[str, tuple[float, float]],
        velocity_range: dict[str, tuple[float, float]],
        term_name: str = "sand",
    ) -> None:
        term = sand_term(env, term_name)
        term.bed.resample(env_ids, env.scene.env_origins[env_ids])
        default_pose = env.scene[term.cfg.asset_name].data.default_root_pose.torch
        default_z = default_pose[env_ids, 2].clone()
        default_pose[env_ids, 2] += term.bed.depth[env_ids]
        try:
            self._reset_root(
                env, env_ids, pose_range, velocity_range, SceneEntityCfg(term.cfg.asset_name)
            )
        finally:
            default_pose[env_ids, 2] = default_z
