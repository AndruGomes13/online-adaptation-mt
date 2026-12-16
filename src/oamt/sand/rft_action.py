"""Granular terrain (sand) for PhysX: virtual sand whose 3D-RFT resistive forces act on chosen bodies.

PhysX simulates only the hard ground. The sand lies over it as a flat bed per env, `depth` above the env origin (the
ground must be a plane; use `reset_root_on_sand` as the root reset event), or with `terrain=True` in the terrain's
sand pits (`env.scene.terrain.sand_tiles`, as `MixedTerrainImporter` builds them).

Each listed body is covered with surface elements; the submerged ones receive the 3D-RFT stress, and the summed
wrench (about the centre of mass, where the simulator applies external forces) acts on the body at every physics
substep. Unlisted bodies pass through the sand. `elastoplastic` selects the variant stable on light links such as
feet (PhysX only).

Usage: add `sand = RFTSandActionCfg(asset_name="robot", bodies=[RFTBodyCfg(...)])` to the task's actions. It is an
action term (with no action dimensions) because `ActionManager.apply_action` runs at every physics substep on PhysX;
Newton handles the decimation itself, so there the wrench is applied once per env step.
Upstream: robotic_world_model `mbrl/sand/rft_sand.py` (master, #9).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, cast

import torch
import warp as wp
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

from oamt.sand import rft3d, rft_kernels

if TYPE_CHECKING:  # importing the env classes loads USD, which must wait for Kit on Isaac Sim
    from isaaclab.envs import ManagerBasedEnv


def _uniform(lo: float, hi: float, n: int, device: torch.device | str) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, device=device)


def _vec3(t: torch.Tensor) -> wp.array[wp.vec3]:
    return wp.from_torch(t, dtype=wp.vec3)


@configclass
class SandBedCfg:
    """Per-env sand: depth (flat bed only) and material, each drawn uniformly from its range at every reset."""

    # [m] sand above the hard ground (0: hard ground only)
    depth_range: tuple[float, float] = (0.15, 0.15)
    rho_c_range: tuple[float, float] = (1150.0, 1150.0)  # [kg/m^3] critical (packed bulk) density
    mu_int_range: tuple[float, float] = (0.6, 0.6)  # internal friction (~0.5-0.7 for dry sand)
    mu_surf_range: tuple[float, float] = (0.4, 0.4)  # body-grain surface friction


class SandBed:
    """Per-env material, and the flat bed's depth and surface height."""

    def __init__(self, cfg: SandBedCfg, num_envs: int, device: torch.device | str) -> None:
        self.cfg = cfg
        # the kernels share these tensors: write them in place only
        self.depth = torch.zeros(num_envs, device=device)
        self.surface_z = torch.zeros(num_envs, device=device)  # [m] world sand surface height
        self.xi = torch.zeros(num_envs, device=device)  # [N/m^3] media scaling coefficient
        self.mu_surf = torch.zeros(num_envs, device=device)

    def resample(self, env_ids: torch.Tensor, origins: torch.Tensor) -> None:
        """Draw the flat bed's depth and the material for `env_ids`, whose env origins are `origins` [n, 3]."""
        cfg, n, dev = self.cfg, len(env_ids), self.depth.device
        self.depth[env_ids] = _uniform(*cfg.depth_range, n, dev)
        self.surface_z[env_ids] = origins[:, 2] + self.depth[env_ids]
        self.resample_material(env_ids)

    def resample_material(self, env_ids: torch.Tensor) -> None:
        cfg, n, dev = self.cfg, len(env_ids), self.depth.device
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
    """Applies the 3D-RFT wrench of the sand to the configured bodies at every physics substep (no actions)."""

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
                elem_body.append(torch.full((len(grid.areas),), len(body_ids), dtype=torch.int32))
                body_ids.append(body_id)
        if cfg.elastoplastic is not None:
            from isaaclab_newton.physics import NewtonCfg  # noqa: PLC0415  # loads USD, which must wait for Kit

            if isinstance(env.cfg.sim.physics, NewtonCfg):
                raise ValueError(
                    "The elastoplastic sand needs PhysX: once per env step on Newton, its spring is unstable."
                )
        dev = self.device
        self.body_ids = torch.tensor(body_ids, device=dev)  # asset index of each sand body
        self._points = _vec3(torch.cat(points).to(dev))
        self._normals = _vec3(torch.cat(normals).to(dev))
        self._areas = wp.from_torch(torch.cat(areas).to(dev))
        self._elem_body = wp.from_torch(torch.cat(elem_body).to(dev))
        self._body_ids = wp.from_torch(self.body_ids.int())
        self.bed = SandBed(cfg.bed, self.num_envs, dev)
        self._all_envs = torch.arange(self.num_envs, device=dev)
        if cfg.terrain:
            tiles: rft_kernels.SandTiles | None = getattr(env.scene.terrain, "sand_tiles", None)
            if tiles is None:
                raise ValueError(
                    "RFTSandActionCfg.terrain needs a terrain with sand pits (`sand_tiles`), "
                    f"got {type(env.scene.terrain).__name__}."
                )
            self.geometry = tiles.geometry()
            self.bed.resample_material(self._all_envs)
        else:
            self.geometry = rft_kernels.bed_geometry(self.bed.surface_z, self.bed.depth)
            self.bed.resample(self._all_envs, self._env.scene.env_origins)
        self._xi, self._mu = wp.from_torch(self.bed.xi), wp.from_torch(self.bed.mu_surf)
        shape = (self.num_envs, len(body_ids))
        # sand force on each body, mean over the physics substeps of the last env step, world frame [N]
        self.body_force = torch.zeros(*shape, 3, device=dev)
        # the wrench of the current substep, and the elastoplastic state: each body's anchor (world frame), whether
        # it has one, and its submerged element count
        self._force = torch.zeros(*shape, 3, device=dev)
        self._torque = torch.zeros(*shape, 3, device=dev)
        self.anchor = torch.zeros(*shape, 3, device=dev)
        self.anchored = torch.zeros(shape, dtype=torch.int32, device=dev)
        self._submerged = torch.zeros_like(self.anchored)
        self._wp_force, self._wp_torque = _vec3(self._force), _vec3(self._torque)
        self._wp_anchor = _vec3(self.anchor)
        self._wp_anchored = wp.from_torch(self.anchored)
        self._wp_submerged = wp.from_torch(self._submerged)
        self._raw_actions = torch.zeros(self.num_envs, 0, device=dev)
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
        ids = self._all_envs[slice(None) if env_ids is None else env_ids]
        self.body_force[ids] = 0.0
        self.anchored[ids] = 0
        # the flat bed is drawn by `reset_root_on_sand`, before the robot is placed
        if self.cfg.terrain:
            self.bed.resample_material(ids)
        return {}

    def apply_actions(self) -> None:
        force, torque = self.compute_wrench()
        self._substep += 1
        self.body_force += (force - self.body_force) / self._substep
        self._asset.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=force, torques=torque, body_ids=self.body_ids, is_global=True
        )

    def compute_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Sand force and moment about the centre of mass of every body, world frame, each [N, B, 3].

        The returned tensors are overwritten at the next call.
        """
        data, dev = self._asset.data, self._force.device
        pose = [data.body_link_pos_w.warp, data.body_link_quat_w.warp]
        com = data.body_com_pos_w.warp
        elements = [self._elem_body, self._body_ids, self._points, self._normals, self._areas]
        dim = (self.num_envs, self._areas.shape[0])
        wrench = [self._wp_force, self._wp_torque]
        self._force.zero_()
        self._torque.zero_()
        ep = self.cfg.elastoplastic
        if ep is None:
            rft = [self.geometry, self._xi, self._mu, self.cfg.v_eps, int(self.cfg.plastic)]
            vel = [data.body_link_lin_vel_w.warp, data.body_link_ang_vel_w.warp]
            inputs = [*rft, *pose, *vel, com, *elements]
            rft_kernels.launch(rft_kernels.rft_wrench, dim, inputs, wrench, dev)
            return self._force, self._torque
        self._submerged.zero_()
        rft_kernels.launch(
            rft_kernels.rft_yield,
            dim,
            [self.geometry, self._xi, self._mu, *pose, com, *elements, self._wp_anchor],
            [*wrench, self._wp_submerged],
            dev,
        )
        rft_kernels.launch(
            rft_kernels.elastoplastic_update,
            tuple(self.anchored.shape),
            [
                com,
                data.body_com_lin_vel_w.warp,
                self._body_ids,
                ep.stiffness,
                ep.damping,
                self._wp_submerged,
            ],
            [self._wp_anchor, self._wp_anchored, *wrench],
            dev,
        )
        return self._force, self._torque

    def sand_under(self, points_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Surface height and depth [m] of the sand under world points (envs, M, 3), each (envs, M); 0 off it."""
        return rft_kernels.query(self.geometry, points_w)


@configclass
class ElastoplasticCfg:
    """The spring that holds a body to its anchor in the sand until 3D-RFT yields (`oamt.sand.rft_kernels`).

    Explicit at the physics step dt on a link of mass m, it is stable for K dt^2 / m well under 4 and C dt / m under 1.
    The drag is capped at the sand's resistance and light (5% of critical under 15 kg), so firm sand bounces: below
    yield it gives a slow press of 147 N back its 1.1 J, 17% of the work at rho_c 500 and 88% at 3310.
    """

    stiffness: float = 1.0e4  # K [N/m]
    damping: float = 40.0  # C [N s/m]


@configclass
class RFTSandActionCfg(ActionTermCfg):
    class_type: type = RFTSandAction

    bodies: list[RFTBodyCfg] = MISSING
    bed: SandBedCfg = SandBedCfg()
    terrain: bool = False  # the terrain's sand pits instead of a flat bed per env
    v_eps: float = 0.03  # [m/s] static-support velocity, see rft3d; pure 3D-RFT only
    plastic: bool = True  # no spring-back, see rft3d; pure 3D-RFT only
    # the stable elastoplastic variant (None: pure 3D-RFT, as calibrated); see `ElastoplasticCfg`
    elastoplastic: ElastoplasticCfg | None = None


# A fit to Newton MPM sand (friction 0.6, density 1600 kg/m^3, voxel 2 cm) under a G1 foot box: xi from
# `oamt-calibrate record <json>` then `oamt-calibrate fit <json>`; mu_surf and v_eps stay the old repo's (the fit
# gives mu_surf 0.81 and puts v_eps at its 0.001 bound).
NEWTON_SAND_MU06 = RFTSandActionCfg(
    bed=SandBedCfg(rho_c_range=(4200.0, 4200.0), mu_int_range=(0.6, 0.6), mu_surf_range=(0.8, 0.8)),
    v_eps=0.01,
)


def sand_term(env: ManagerBasedEnv, name: str = "sand") -> RFTSandAction:
    """The sand action term of `env`."""
    return cast(RFTSandAction, env.action_manager.get_term(name))


class reset_root_on_sand(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """Reset event: resample the flat sand bed, then the uniform root reset from a height raised by the new depth."""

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
