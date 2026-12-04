"""Materials for the strip pit, for evaluation.

* gravel: loose stones filling the pit, an Isaac Lab rigid-object collection (any backend).
* balance_boards: boards filling the pit, each on a limited, sprung hinge along x (Newton).
* seesaw: a plank on a fulcrum above the flush pit, its entry end down (Newton).
* snow, mud: a height field filling the pit, carved after every env step under each loaded foot to
  the sinkage at which a Bekker pressure p = k z^n carries the load (Newton). Plastic: prints only
  deepen. Mud also drags on the feet sunk into it.
* foam: the flush pit floor with compliant contact, a damped spring that gives some energy back.
* ice: the flush pit floor with low friction that wins over the feet's.
* water: a pool reached down ramps; buoyancy and drag on the robot's bodies, no free surface.

The Newton materials are added to every world by builder hooks (`newton_hooks`). Each ground's
runtime (`Material`) puts it back per batch and updates it per env step. The pit of the layout
sets each material's extent and depth.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.materials import (
    RigidBodyMaterialBaseCfg,
    RigidBodyMaterialFragment,
    UsdPhysicsRigidBodyMaterialCfg,
)
from isaaclab_newton.sim.schemas import NewtonCollisionCfg
from isaaclab_physx.sim.spawners.materials import PhysxMaterialCfg

from oamt.strip.layout import StripLayout
from oamt.terrain.tiles import tile_material

if TYPE_CHECKING:  # the env classes and Newton's builder load USD, which must wait for Kit
    from isaaclab.assets import RigidObjectCollection
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import ContactSensor
    from newton import ModelBuilder


WorldHook = Callable[["ModelBuilder", int, np.ndarray, np.ndarray], None]
"""Adds to one Newton world: (builder, world index, world position, world quaternion xyzw)."""
HINGE = "strip_hinge"  # label suffix of the joints `reset_hinges` puts back
SOIL = "strip_soil"  # label of the soil height fields
PIT_FLOOR = r"/GroundPitFloor/"  # matches the Newton shape labels of the pit floor
IDENTITY = (0.0, 0.0, 0.0, 1.0)
GRAVITY = 9.81


@dataclass(frozen=True)
class GravelCfg:
    stone: float = 0.05  # [m] nominal edge
    density: float = 2500.0
    friction: float = 0.8
    seed: int = 0


@dataclass(frozen=True)
class BoardsCfg:
    """Boards side by side along the pit, each on a hinge along x."""

    count: int = 4
    gap: float = 0.03  # [m] between boards and to the pit walls
    max_angle: float = 14.0  # [deg]
    stiffness: float = 10.0  # [N m / rad]
    damping: float = 3.0  # [N m s / rad]
    thickness: float = 0.04
    density: float = 600.0


@dataclass(frozen=True)
class SeesawCfg:
    """A plank on a hinge along y; it tips until an end rests on the ground."""

    width: float = 1.0
    thickness: float = 0.05
    pivot_height: float = 0.12  # [m] of the plank's underside at the hinge, above the runways
    offset: float = 0.05  # [m] of the hinge past the middle, so the plank rests entry end down
    damping: float = 20.0  # [N m s / rad]
    density: float = 600.0


@dataclass(frozen=True)
class SoilCfg:
    k: float = 3.0e5  # [Pa / m^n]
    n: float = 1.0
    max_sink: float = 0.07  # [m]
    drag: float = 0.0  # [N / (m depth * m/s)] on each foot below the undisturbed surface
    res: float = 0.02  # [m] grid spacing
    headroom: float = 0.05  # [m] height range above the undisturbed surface
    friction: float = 0.4
    color: tuple[float, float, float] = (0.80, 0.87, 0.97)
    foot_bodies: str = ".*FOOT"
    foot_radius: float = 0.03  # [m] spherical feet


SNOW = SoilCfg()
MUD = SoilCfg(k=3.5e5, max_sink=0.06, drag=2000.0, friction=0.5, color=(0.33, 0.25, 0.19))


@dataclass(frozen=True)
class FoamCfg:
    """Damping ratio ~0.25 for a 12 kg share of the robot on one foot: it springs back."""

    stiffness: float = 3.0e3  # [N/m] per contact
    damping: float = 100.0  # [N s/m]
    friction: float = 0.9
    color: tuple[float, float, float] = (0.97, 0.83, 0.55)


@dataclass(frozen=True)
class IceCfg:
    friction: float = 0.1
    color: tuple[float, float, float] = (0.78, 0.9, 0.98)


@dataclass(frozen=True)
class WaterCfg:
    level: float = -0.02  # [m] of the surface, relative to the runways
    density: float = 1000.0
    drag_coef: float = 1.0
    body_density: float = 1000.0  # a body's volume is its mass over this


def gravel_cfg(layout: StripLayout, cfg: GravelCfg) -> RigidObjectCollectionCfg:
    """Stones on a jittered grid, as many layers as fill the pit."""
    rng = np.random.default_rng(cfg.seed)
    pitch = cfg.stone * 1.08
    nx, ny = int(layout.pit_length / pitch), int(layout.pit_width / pitch)
    layers = max(1, round(layout.pit_depth / cfg.stone))
    friction = cfg.friction
    material = UsdPhysicsRigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction)
    stones = {}
    for layer in range(layers):
        for i in range(nx):
            for j in range(ny):
                edge = cfg.stone * rng.uniform(0.8, 0.95)  # below the pitch: no initial overlap
                size = (edge, edge * rng.uniform(0.8, 1.0), edge * rng.uniform(0.7, 1.0))
                pos = (
                    (i + 0.5) * layout.pit_length / nx,
                    -layout.pit_width / 2 + (j + 0.5) * layout.pit_width / ny,
                    -layout.pit_depth + (layer + 0.5) * pitch,
                )
                yaw = rng.uniform(0.0, math.pi)
                name = f"stone_{len(stones)}"
                stones[name] = RigidObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Gravel/{name}",
                    spawn=sim_utils.CuboidCfg(
                        size=size,
                        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                        mass_props=sim_utils.MassPropertiesCfg(density=cfg.density),
                        collision_props=[
                            sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                            # Newton's default 0.1 m gap pairs every stone with ~30 neighbours
                            NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.005),
                        ],
                        physics_material=material,
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=pos, rot=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
                    ),
                )
    # Isaac Lab matches every object's prim path against every clone template with re.compile; past
    # the 512 patterns `re` caches, each call recompiles and the build grows as stones^2 (2.6k
    # stones: >15 min instead of a minute)
    re._MAXCACHE = max(re._MAXCACHE, 4 * len(stones))  # ty: ignore[missing-attribute]  # noqa: SLF001
    return RigidObjectCollectionCfg(rigid_objects=stones)


def reset_gravel(env: ManagerBasedEnv) -> None:
    """Put every stone back at its start pose, at rest."""
    gravel = cast("RigidObjectCollection", env.scene["gravel"])
    pose = gravel.data.default_body_pose.torch.clone()
    pose[..., :3] += env.scene.env_origins[:, None]
    gravel.write_body_pose_to_sim_index(body_poses=pose)
    gravel.write_body_velocity_to_sim_index(body_velocities=torch.zeros_like(pose[..., :6]))


def boards_hook(layout: StripLayout, cfg: BoardsCfg) -> WorldHook:
    """Newton world hook adding the boards, level and flush with the runways at rest."""
    length = (layout.pit_length - (cfg.count + 1) * cfg.gap) / cfg.count
    half = (length / 2, layout.pit_width / 2 - cfg.gap, cfg.thickness / 2)
    lim = math.radians(cfg.max_angle)
    swing = half[1] * math.sin(lim) + cfg.thickness
    if swing > layout.pit_depth:
        raise ValueError(
            f"the boards swing {swing:.3f} m below the runways; the pit is {layout.pit_depth} m deep"
        )

    def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
        import newton  # noqa: PLC0415

        shape = newton.ModelBuilder.ShapeConfig(density=cfg.density, mu=1.0)
        for i in range(cfg.count):
            x = cfg.gap + length / 2 + i * (length + cfg.gap)
            center = wp.transform((pos[0] + x, pos[1], pos[2] - half[2]), wp.quat(*IDENTITY))
            body = builder.add_link(xform=center, label=f"board_{i}")
            builder.add_shape_box(
                body, hx=half[0], hy=half[1], hz=half[2], cfg=shape, color=(0.86, 0.66, 0.42)
            )
            joint = builder.add_joint_revolute(
                -1,
                body,
                parent_xform=center,
                axis=(1.0, 0.0, 0.0),
                target_ke=cfg.stiffness,  # a drive to 0 rad: the spring
                target_kd=cfg.damping,
                limit_lower=-lim,
                limit_upper=lim,
                armature=0.01,
                label=f"board_{i}_{HINGE}",
            )
            builder.add_articulation([joint])

    return hook


def seesaw_hook(layout: StripLayout, cfg: SeesawCfg) -> WorldHook:
    """Newton world hook adding a plank as long as the pit on a fulcrum.

    The hinge lies in the plank's mid-plane (a hinge below it would let the plank topple away from
    the ground) and `cfg.offset` towards the exit, so the longer entry side rests on the runway and the
    plank tips once the robot passes the hinge. It starts resting, as `reset_hinges` puts it back.
    """
    half = (layout.pit_length / 2, cfg.width / 2, cfg.thickness / 2)
    lim = math.asin(cfg.pivot_height / (half[0] + cfg.offset))  # the entry end on the runway

    def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
        import newton  # noqa: PLC0415

        x = pos[0] + half[0] + cfg.offset
        pivot = wp.transform((x, pos[1], pos[2] + cfg.pivot_height + half[2]), wp.quat(*IDENTITY))
        body = builder.add_link(xform=pivot, label="seesaw")
        builder.add_shape_box(
            body,
            xform=wp.transform((-cfg.offset, 0.0, 0.0), wp.quat(*IDENTITY)),
            hx=half[0],
            hy=half[1],
            hz=half[2],
            cfg=newton.ModelBuilder.ShapeConfig(density=cfg.density, mu=1.0),
            color=(0.78, 0.6, 0.38),
        )
        joint = builder.add_joint_revolute(
            -1,
            body,
            parent_xform=pivot,
            axis=(0.0, 1.0, 0.0),  # a positive angle lowers the exit (+x) end
            target_kd=cfg.damping,
            limit_lower=-lim,
            limit_upper=lim,
            armature=0.01,
            label=f"seesaw_{HINGE}",
        )
        builder.joint_q[builder.joint_q_start[joint]] = -lim
        builder.add_articulation([joint])
        builder.add_shape_box(  # the fulcrum, for show
            -1,
            xform=wp.transform((x, pos[1], pos[2] + cfg.pivot_height / 2), wp.quat(*IDENTITY)),
            hx=0.04,
            hy=half[1],
            hz=cfg.pivot_height / 2,
            cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False),
            color=(0.35, 0.35, 0.38),
        )

    return hook


def reset_hinges(env: ManagerBasedEnv) -> None:
    """Put the hinged boards and seesaws of every env back at their start angle, at rest."""
    from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

    model = NewtonManager.get_model()
    joints = [j for j, label in enumerate(model.joint_label) if label.endswith(HINGE)]
    if not joints:
        return
    assert model.joint_q_start is not None and model.joint_qd_start is not None
    assert model.joint_articulation is not None
    q = torch.as_tensor(model.joint_q_start.numpy()[joints], device=env.device)
    qd = torch.as_tensor(model.joint_qd_start.numpy()[joints], device=env.device)
    state = NewtonManager.get_state_0()
    assert state.joint_q is not None and state.joint_qd is not None and model.joint_q is not None
    wp.to_torch(state.joint_q)[q] = wp.to_torch(model.joint_q)[q]
    wp.to_torch(state.joint_qd)[qd] = 0.0
    articulations = model.joint_articulation.numpy()[joints].reshape(env.num_envs, -1)
    NewtonManager.invalidate_fk(
        env_ids=wp.array(np.arange(env.num_envs), dtype=wp.int32, device=env.device),
        articulation_ids=wp.array(articulations, dtype=wp.int32, device=env.device),
    )


def soil_hook(layout: StripLayout, cfg: SoilCfg) -> WorldHook:
    """Newton world hook adding the soil height field, its base on the pit floor."""

    def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
        import newton  # noqa: PLC0415

        nrow, ncol = _grid_shape(layout, cfg)
        field = newton.Heightfield(
            data=np.zeros((nrow, ncol), np.float32),  # SoilField writes the surface
            nrow=nrow,
            ncol=ncol,
            hx=layout.pit_length / 2,
            hy=layout.pit_width / 2,
            min_z=0.0,
            max_z=layout.pit_depth + cfg.headroom,
        )
        center = (pos[0] + layout.pit_length / 2, pos[1], pos[2] - layout.pit_depth)
        builder.add_shape_heightfield(
            xform=wp.transform(center, wp.quat(*IDENTITY)),
            heightfield=field,
            cfg=newton.ModelBuilder.ShapeConfig(mu=cfg.friction),
            color=cfg.color,
            label=SOIL,
        )

    return hook


def _grid_shape(layout: StripLayout, cfg: SoilCfg) -> tuple[int, int]:
    return round(layout.pit_width / cfg.res) + 1, round(layout.pit_length / cfg.res) + 1


@contextlib.contextmanager
def newton_hooks(hooks: list[WorldHook]) -> Generator[None]:
    """Register `hooks` while the env is built (the Newton model is assembled then)."""
    from isaaclab_newton.cloner import newton_builder_world_hook  # noqa: PLC0415

    with contextlib.ExitStack() as stack:
        for hook in hooks:
            stack.enter_context(newton_builder_world_hook(hook))
        yield


def bekker_sinkage(load: torch.Tensor, cfg: SoilCfg) -> torch.Tensor:
    """Sinkage z [m] of a sphere of `cfg.foot_radius` carrying `load` [N] at p = k z^n, capped.

    The pressure acts on the projected area of the sunk part, pi (2 r z - z^2) up to z = r and
    pi r^2 beyond, so the carried load grows monotonically with z; bisection finds where it equals
    `load`.
    """
    lo, hi = torch.zeros_like(load), torch.full_like(load, cfg.max_sink)
    for _ in range(30):
        z = (lo + hi) / 2
        short = _carried(z, cfg) < load
        lo, hi = torch.where(short, z, lo), torch.where(short, hi, z)
    return torch.where(_carried(hi, cfg) <= load, hi, (lo + hi) / 2)


def _carried(z: torch.Tensor, cfg: SoilCfg) -> torch.Tensor:
    r = cfg.foot_radius
    area = math.pi * torch.where(z < r, 2 * r * z - z**2, torch.full_like(z, r**2))
    return cfg.k * z**cfg.n * area


def foam_material(cfg: FoamCfg) -> list[RigidBodyMaterialFragment]:
    """The pit floor's material: compliant contact on both backends (Newton also needs `Foam`)."""
    friction = RigidBodyMaterialBaseCfg(static_friction=cfg.friction, dynamic_friction=cfg.friction)
    return tile_material(friction, cfg.stiffness, cfg.damping)


def ice_material(cfg: IceCfg) -> list[RigidBodyMaterialFragment]:
    """The pit floor's material; PhysX's "min" combine lets it win over the feet (Newton: `Ice`)."""
    return [
        UsdPhysicsRigidBodyMaterialCfg(static_friction=cfg.friction, dynamic_friction=cfg.friction),
        PhysxMaterialCfg(friction_combine_mode="min"),
    ]


def water_hook(layout: StripLayout, cfg: WaterCfg) -> WorldHook:
    """Newton world hook adding the water's surface volume, for show (no collision)."""

    def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
        import newton  # noqa: PLC0415

        depth = layout.pit_depth + cfg.level
        center = (pos[0] + layout.pit_length / 2, pos[1], pos[2] + cfg.level - depth / 2)
        builder.add_shape_box(
            -1,
            xform=wp.transform(center, wp.quat(*IDENTITY)),
            hx=layout.pit_length / 2,
            hy=layout.pit_width / 2,
            hz=depth / 2,
            cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False),
            color=(0.45, 0.65, 0.9),
        )

    return hook


class Material:
    """A ground's runtime: put back at the start of each batch, updated after every env step."""

    def reset(self) -> None:
        pass

    def update(self) -> None:
        pass


class Gravel(Material):
    def __init__(self, env: ManagerBasedEnv) -> None:
        self.env = env

    def reset(self) -> None:
        reset_gravel(self.env)


class Hinges(Material):
    def __init__(self, env: ManagerBasedEnv) -> None:
        self.env = env

    def reset(self) -> None:
        reset_hinges(self.env)


class Foam(Material):
    """On Newton, the pit floor's compliance made to act like PhysX's compliant contact."""

    def __init__(self, env: ManagerBasedEnv) -> None:
        from oamt.terrain.mujoco_contacts import soft_shapes_like_physx  # noqa: PLC0415

        soft_shapes_like_physx(PIT_FLOOR)


class Ice(Material):
    """On Newton, the pit floor's friction made to win over the feet's (MuJoCo takes the larger)."""

    def __init__(self, env: ManagerBasedEnv) -> None:
        from oamt.terrain.mujoco_contacts import prioritize_shapes  # noqa: PLC0415

        prioritize_shapes(PIT_FLOOR)


class Water(Material):
    """Buoyancy and quadratic drag on every robot body below the surface, over the pit.

    Each body is a sphere of its mass over `cfg.body_density`; the submerged share is linear in its
    depth. The forces act at the centres of mass as permanent wrenches, set after each env step.
    """

    def __init__(self, env: ManagerBasedEnv, layout: StripLayout, cfg: WaterCfg) -> None:
        self.env, self.layout, self.cfg = env, layout, cfg
        self.robot = env.scene["robot"]
        volume = self.robot.data.body_mass.torch / cfg.body_density  # (envs, bodies)
        self.volume = volume
        self.radius = (3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0)

    def reset(self) -> None:
        self._apply(torch.zeros_like(self.robot.data.body_com_pos_w.torch))

    def update(self) -> None:
        cfg, layout = self.cfg, self.layout
        pos = self.robot.data.body_com_pos_w.torch - self.env.scene.env_origins[:, None]
        vel = self.robot.data.body_com_lin_vel_w.torch
        over = (pos[..., 0] > 0.0) & (pos[..., 0] < layout.pit_length)
        over &= pos[..., 1].abs() < layout.pit_width / 2
        r = self.radius
        share = ((cfg.level - (pos[..., 2] - r)) / (2.0 * r)).clamp(0.0, 1.0) * over
        force = -0.5 * cfg.density * cfg.drag_coef * (math.pi * r**2 * share)[..., None]
        force = force * vel.norm(dim=-1, keepdim=True) * vel
        force[..., 2] += cfg.density * GRAVITY * self.volume * share
        self._apply(force)

    def _apply(self, force: torch.Tensor) -> None:
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=force, torques=torch.zeros_like(force), is_global=True
        )


class SoilField(Material):
    """The soil surface of every env, carved under the feet and written into the height fields.

    Newton's collision pipeline reads `model.heightfield_elevations` every step, so an edit takes
    effect at once. MuJoCo Warp keeps one copy of a height field for all worlds (env 0's); it only
    matters if MuJoCo's own collision is on, which the strip's physics preset turns off. With
    `cfg.drag`, each foot below the undisturbed surface is dragged in proportion to its depth.
    """

    def __init__(self, env: ManagerBasedEnv, layout: StripLayout, cfg: SoilCfg) -> None:
        from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

        model = NewtonManager.get_model()
        assert model.heightfield_elevations is not None and model.heightfield_data is not None
        assert model.shape_heightfield_index is not None
        shapes = [i for i, label in enumerate(model.shape_label) if label.endswith(SOIL)]
        if len(shapes) != env.num_envs:
            raise RuntimeError(f"found {len(shapes)} soil height fields for {env.num_envs} envs")
        self.cfg, self.layout, self.env = cfg, layout, env
        self.top = layout.pit_depth + cfg.headroom
        self.elevations = wp.to_torch(model.heightfield_elevations)
        mjw = getattr(NewtonManager._solver, "mjw_model", None)  # noqa: SLF001
        self.mj_elevations = None if mjw is None else wp.to_torch(mjw.hfield_data)
        nrow, ncol = _grid_shape(layout, cfg)
        index = model.shape_heightfield_index.numpy()[shapes]
        offsets = torch.as_tensor(model.heightfield_data.numpy()["data_offset"][index])
        cells = torch.arange(nrow * ncol)
        self.index = (offsets[:, None] + cells).to(env.device)  # (envs, cells) into the elevations
        self.robot = env.scene["robot"]
        self.feet, names = self.robot.find_bodies(cfg.foot_bodies)
        self.sensor = cast("ContactSensor", env.scene["contact_forces"])
        self.sensor_feet, _ = self.sensor.find_bodies(names, preserve_order=True)
        ys = torch.linspace(-layout.pit_width / 2, layout.pit_width / 2, nrow, device=env.device)
        xs = torch.linspace(0.0, layout.pit_length, ncol, device=env.device)
        self.y, self.x = torch.meshgrid(ys, xs, indexing="ij")
        self.height = torch.full((env.num_envs, nrow, ncol), layout.pit_depth, device=env.device)
        self.reset()  # the height fields start empty

    def reset(self) -> None:
        # a new tensor: after `update` under inference mode, `height` cannot be written in place
        self.height = torch.full_like(self.height, self.layout.pit_depth)
        self._write()
        if self.cfg.drag > 0.0:
            self._drag(torch.zeros(self.env.num_envs, len(self.feet), 3, device=self.env.device))

    def update(self) -> None:
        """Deepen the prints of the feet that carry load and drag the feet sunk into the soil."""
        cfg = self.cfg
        forces = self.sensor.data.net_forces_w_history.torch[:, :, self.sensor_feet, 2]
        load = forces.mean(dim=1).clamp(min=0.0)  # over the substeps of the env step
        sink = bekker_sinkage(load, cfg)  # (envs, feet)
        feet = self.robot.data.body_pos_w.torch[:, self.feet] - self.env.scene.env_origins[:, None]
        r = cfg.foot_radius
        # print radius, plus a cell: the surface is interpolated between nodes
        radius = torch.sqrt((2 * r * sink - sink**2).clamp(min=0.0)) + cfg.res
        dx = self.x - feet[..., 0, None, None]
        dy = self.y - feet[..., 1, None, None]
        inside = (dx**2 + dy**2 < radius[..., None, None] ** 2) & (load[..., None, None] > 0.0)
        floor = self.layout.pit_depth - sink[..., None, None]
        target = torch.where(inside, floor, torch.inf).amin(dim=1)
        carved = torch.minimum(self.height, target)
        if not torch.equal(carved, self.height):
            self.height = carved
            self._write()
        if cfg.drag > 0.0:
            over = (feet[..., 0] > 0.0) & (feet[..., 0] < self.layout.pit_length)
            over &= feet[..., 1].abs() < self.layout.pit_width / 2
            depth = (r - feet[..., 2]).clamp(0.0, cfg.max_sink) * over  # below the runway level
            vel = self.robot.data.body_lin_vel_w.torch[:, self.feet]
            self._drag(-cfg.drag * depth[..., None] * vel)

    def _drag(self, force: torch.Tensor) -> None:
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=force, torques=torch.zeros_like(force), body_ids=self.feet, is_global=True
        )

    def _write(self) -> None:
        normalized = (self.height / self.top).flatten(1)
        self.elevations[self.index] = normalized
        if self.mj_elevations is not None:
            self.mj_elevations[: normalized.shape[1]] = normalized[0]
