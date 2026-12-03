"""Implicit-MPM sand two-way coupled to the MuJoCo-Warp rigid solver of a Newton scene.

Upstream: robotic_world_model `eval_newton/src/eval_newton/sand.py` (newton-eval, #8 #23 #26).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import replace
from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    MPMSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
)
from isaaclab_newton.physics.mpm_manager import NewtonMPMManager
from isaaclab_newton.sim.schemas import NewtonCollisionCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg, MPMPointsCfg

# 3.0.0 has no public lattice API; this is the grid spawner's own
from isaaclab_newton.sim.spawners.mpm.mpm import _generate_grid_particles  # noqa: PLC2701
from newton import StateFlags

PARTICLES_PER_AXIS = 2  # per voxel and axis (8 per voxel)
MAX_SAND_SPEED = 50.0  # [m/s] a faster particle means the MPM simulation of its env has blown up
MJWARP_MAX_CONTACTS = 300  # contacts per world reserved in the rigid solver
JITTER_FRACTION = 0.6  # width of the uniform particle jitter, as a fraction of the particle spacing
YIELD_PRESSURE = 1.0e15  # [Pa] no compressive cap: purely frictional sand
DAMPING = 0.01  # [s] elastic relaxation time of the sand
MPM_MAX_ITERATIONS = 36  # rheology solver iterations per step (Newton default 250)
PROXY_RELAXATION_MODE = (
    "aitken"  # a fixed relaxation either jitters standing legs (1.0) or loses bearing (0.5)
)
COUPLING_ITERATIONS = 5  # rigid-sand coupling iterations per step

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class SandCfg:
    """An axis-aligned block of dry, cohesionless sand in the env frame."""

    lower: Vec3
    upper: Vec3
    voxel_size: float = 0.02  # [m] MPM grid voxel; particles are spaced half of it
    friction: float = 0.6  # internal friction coefficient
    density: float = 1600.0  # [kg/m^3]

    @property
    def particle_spacing(self) -> float:
        return self.voxel_size / PARTICLES_PER_AXIS


def kinematic_box_cfg(
    prim_path: str,
    size: Vec3,
    center: Vec3,
    sand: SandCfg,
    friction: float = 1.0,
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> RigidObjectCfg:
    """A static rigid box that collides with robots and with the sand; `rot` is an (x, y, z, w) quaternion.

    Its contact margin of one particle spacing keeps the particles from leaking through.
    """
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(
                rigid_body_enabled=True, kinematic_enabled=True
            ),
            collision_props=[
                sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                NewtonCollisionCfg(contact_margin=sand.particle_spacing, contact_gap=0.0),
            ],
            physics_material=sim_utils.NewtonMaterialPropertiesCfg(
                static_friction=friction, dynamic_friction=friction
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.45, 0.45, 0.45), roughness=0.5
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=center, rot=rot),
    )


def add_sand(
    scene_cfg: InteractiveSceneCfg,
    sim_cfg: SimulationCfg,
    sand: SandCfg,
    coupled_bodies: list[str],
    name: str = "sand",
    particle_mask: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Spawn `sand` in every env as `scene_cfg.<name>` and couple it to the rigid solver of `sim_cfg.physics`.

    `sim_cfg.physics` must be an uncoupled `NewtonCfg` with a MuJoCo-Warp solver; it is replaced by a coupler of
    that solver and an MPM solver. `coupled_bodies` (prim path regexes) must list every rigid body of the scene:
    the coupled rigid solver simulates only those, and each is a collider for the sand, with
    `contact_margin=sand.particle_spacing` (see `kinematic_box_cfg`). `particle_mask` maps particle positions
    (N, 3) in the env frame to the ones to spawn, which carves the block around colliders inside it.
    """
    rigid = sim_cfg.physics
    if not isinstance(rigid, NewtonCfg) or not isinstance(rigid.solver_cfg, MJWarpSolverCfg):
        raise TypeError(
            f"add_sand needs a NewtonCfg with an uncoupled MuJoCo-Warp solver, got {rigid}"
        )
    setattr(
        scene_cfg,
        name,
        MPMObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=sand_spawner_cfg(sand, particle_mask)
        ),
    )
    rigid_entry = CouplerEntryCfg(
        name="rigid",
        # MuJoCo-Warp drops constraint rows beyond njmax: 4 per pyramidal contact + 64 for joint limits
        solver_cfg=replace(
            rigid.solver_cfg,
            nconmax=max(rigid.solver_cfg.nconmax or 0, MJWARP_MAX_CONTACTS),
            njmax=max(rigid.solver_cfg.njmax or 0, 4 * MJWARP_MAX_CONTACTS + 64),
        ),
        bodies=list(coupled_bodies),
        substeps=rigid.num_substeps,
    )
    mpm_entry = CouplerEntryCfg(
        name="mpm",
        solver_cfg=MPMSolverCfg(
            voxel_size=sand.voxel_size,
            max_iterations=MPM_MAX_ITERATIONS,
            collider_basis="pic27",
            separate_worlds=True,
        ),
        all_particles=True,
        include_child_joints=False,
        substeps=1,  # with more, Newton 1.6.1 feeds back only 1 / substeps of the load (newton#5517)
        in_place=True,
    )
    proxy = CouplerProxyMappingCfg(
        source="rigid",
        destination="mpm",
        bodies=list(coupled_bodies),
        proxy_relaxation_mode=PROXY_RELAXATION_MODE,
        collision_pipeline=None,
    )
    sim_cfg.physics = NewtonCfg(
        solver_cfg=CouplerProxyCfg(
            entries=[rigid_entry, mpm_entry], proxies=[proxy], iterations=COUPLING_ITERATIONS
        ),
        collision_cfg=NewtonCollisionPipelineCfg(soft_contact_max=0),
        soft_contact_cfg=rigid.soft_contact_cfg,
        default_shape_cfg=rigid.default_shape_cfg,
        num_substeps=1,
        use_cuda_graph=rigid.use_cuda_graph,
        load_visual_shapes=rigid.load_visual_shapes,
    )


def sand_spawner_cfg(
    sand: SandCfg, particle_mask: Callable[[np.ndarray], np.ndarray] | None = None
) -> MPMGridCfg | MPMPointsCfg:
    """Particle spawner filling the `sand` block, only where `particle_mask` is True if given."""
    grid = MPMGridCfg(
        lower=sand.lower,
        upper=sand.upper,
        voxel_size=sand.voxel_size,
        particles_per_cell=PARTICLES_PER_AXIS,
        particle_placement="cell_center",
        jitter=JITTER_FRACTION * sand.particle_spacing,
        material=MPMParticleMaterialCfg(
            density=sand.density,
            friction=sand.friction,
            yield_pressure=YIELD_PRESSURE,
            damping=DAMPING,
        ),
    )
    if particle_mask is None:
        return grid
    positions, _, masses, radii = _generate_grid_particles(
        grid
    )  # the same lattice the grid spawner makes
    mask = particle_mask(positions)
    if not mask.any():
        raise ValueError("particle_mask removed every sand particle")
    return MPMPointsCfg(
        positions=positions[mask].tolist(),
        mass=float(masses[0]),
        radius=float(radii[0]),
        material=grid.material,
    )


def reset_sand_solver(num_envs: int, env_ids: torch.Tensor | None = None) -> None:
    """Reset the MPM solver history of `env_ids` (all if None) after resetting those envs.

    The asset reset restores the particles but not the solver history, and sand with stale history blows up a few
    steps later. Only the particle history is reset: resetting all state would also send the coupled rigid bodies
    (a robot's joints) back to the model defaults (#26).
    """
    mask = None
    if env_ids is not None:  # one entry per world plus a final one for global entities
        selected = torch.zeros(num_envs + 1, dtype=torch.bool, device=env_ids.device)
        selected[env_ids] = True
        mask = wp.from_torch(selected)
    NewtonMPMManager.reset_solver_state(world_mask=mask, flags=StateFlags.PARTICLE)


def sand_diverged(
    particle_pos: torch.Tensor, particle_vel: torch.Tensor, max_speed: float = MAX_SAND_SPEED
) -> torch.Tensor:
    """Per env, whether any particle is non-finite or faster than `max_speed`; inputs are (num_envs, N, 3)."""
    finite = particle_pos.isfinite().all(dim=2)
    slow = particle_vel.norm(dim=2) <= max_speed  # False for NaN / inf
    return ~(finite & slow).all(dim=1)
