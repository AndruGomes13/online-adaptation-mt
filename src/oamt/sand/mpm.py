"""Implicit-MPM sand two-way coupled to the MuJoCo-Warp rigid solver of a Newton scene.

Upstream: robotic_world_model `eval_newton/src/eval_newton/sand.py` (newton-eval, #8 #23 #26).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.schemas import CollisionFragment
from isaaclab.sim.spawners.materials import RigidBodyMaterialFragment
from isaaclab.utils import replace
from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    MPMSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
)
from isaaclab_newton.sim.schemas import NewtonCollisionCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg, MPMPointsCfg

# 3.0.0 has no public lattice API; this is the grid spawner's own
from isaaclab_newton.sim.spawners.mpm.mpm import _generate_grid_particles  # noqa: PLC2701
from isaaclab_physx.sim.schemas import PhysxCollisionCfg

PARTICLES_PER_AXIS = 2  # per voxel and axis (8 per voxel)
MAX_SAND_SPEED = 50.0  # [m/s] a faster particle means the MPM simulation of its env has blown up
MJWARP_MAX_CONTACTS = 300  # contacts per world reserved in the rigid solver
JITTER_FRACTION = 0.6  # width of the uniform particle jitter, as a fraction of the particle spacing
YIELD_PRESSURE = 1.0e15  # [Pa] no compressive cap: purely frictional sand
DAMPING = 0.01  # [s] elastic relaxation time of the sand
MPM_MAX_ITERATIONS = 36  # rheology solver iterations per step (Newton default 250)
# a fixed relaxation either jitters standing legs (1.0) or loses bearing (0.5)
PROXY_RELAXATION_MODE = "aitken"
COUPLING_ITERATIONS = 5  # rigid-sand coupling iterations per step
SAND_NAME = "sand"  # the scene entity the sand is spawned as
# [m] how far ahead of its rest distance PhysX starts a contact of a collider with a margin (`collision_props`)
PHYSX_CONTACT_BAND = 0.002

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


def collision_props(margin: float) -> list[CollisionFragment]:
    """Collision of a shape inflated by `margin` [m]: Newton's contact margin, with no gap, and PhysX's rest offset.

    OVPhysX reads Newton's margin as its rest offset and margin + gap as its contact offset, which it raises to 0.1 mm
    above the rest offset when they are equal. With that sliver PhysX starts a contact only once it is due, and a
    foot crossing from one box onto the next, from the ice slab onto the exit runway, takes forces beyond the
    friction cone there: PhysX-trained policies stall at the end of the ice, where they cross on Newton. A contact
    offset `PHYSX_CONTACT_BAND` beyond the rest offset lets PhysX see a contact coming, as on the training terrain.
    Newton keeps no gap: one would change MuJoCo's contacts.
    """
    return [
        sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        NewtonCollisionCfg(contact_margin=margin, contact_gap=0.0),
        PhysxCollisionCfg(contact_offset=margin + PHYSX_CONTACT_BAND, rest_offset=margin),
    ]


def kinematic_box_cfg(
    prim_path: str,
    size: Vec3,
    center: Vec3,
    margin: float,
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    physics_material: list[RigidBodyMaterialFragment] | None = None,
    color: tuple[float, float, float] = (0.45, 0.45, 0.45),
) -> RigidObjectCfg:
    """A static rigid box that collides with robots and with the sand; `rot` is an (x, y, z, w) quaternion.

    A contact `margin` of one particle spacing keeps sand particles from leaking through. Without a
    `physics_material` its friction is 1.0.
    """
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(
                rigid_body_enabled=True, kinematic_enabled=True
            ),
            collision_props=collision_props(margin),
            physics_material=physics_material
            or sim_utils.NewtonMaterialPropertiesCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=center, rot=rot),
    )


def add_sand(
    scene_cfg: InteractiveSceneCfg,
    sim_cfg: SimulationCfg,
    sand: SandCfg,
    coupled_bodies: list[str],
    particle_mask: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Spawn `sand` in every env as `scene_cfg.<SAND_NAME>`, coupled to the MuJoCo-Warp solver of `sim_cfg.physics`.

    `coupled_bodies` (prim path regexes) must list every rigid body of the scene: the coupled rigid solver
    simulates only those, and each is a collider for the sand, with `contact_margin=sand.particle_spacing`
    (see `kinematic_box_cfg`). `particle_mask` maps particle positions (N, 3) in the env frame to the ones to
    spawn, which carves the block around colliders inside it.
    """
    rigid = sim_cfg.physics
    if not isinstance(rigid, NewtonCfg) or not isinstance(rigid.solver_cfg, MJWarpSolverCfg):
        raise TypeError(
            f"add_sand needs a NewtonCfg with an uncoupled MuJoCo-Warp solver, got {rigid}"
        )
    setattr(
        scene_cfg,
        SAND_NAME,
        MPMObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{SAND_NAME}", spawn=sand_spawner_cfg(sand, particle_mask)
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
    positions, _, masses, radii = _generate_grid_particles(grid)
    mask = particle_mask(positions)
    if not mask.any():
        raise ValueError("particle_mask removed every sand particle")
    return MPMPointsCfg(
        positions=positions[mask].tolist(),
        mass=float(masses[0]),
        radius=float(radii[0]),
        material=grid.material,
    )


def sand_diverged(particle_pos: torch.Tensor, particle_vel: torch.Tensor) -> torch.Tensor:
    """Per env, whether any particle is non-finite or faster than MAX_SAND_SPEED; inputs are (num_envs, N, 3)."""
    finite = particle_pos.isfinite().all(dim=2)
    slow = particle_vel.norm(dim=2) <= MAX_SAND_SPEED  # False for NaN / inf
    return ~(finite & slow).all(dim=1)
