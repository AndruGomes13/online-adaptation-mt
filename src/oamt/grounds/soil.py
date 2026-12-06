"""Snow, mud and memory foam: a Newton height field filling the patch, carved under each loaded foot.

After every env step a print sinks at once to the depth at which a Bekker pressure p = k z^n carries the foot's
load. Snow and mud are plastic: a print never rises again. Memory foam rises back toward its rest at `recovery`.
Mud also drags on the feet sunk into it. Between updates the surface is rigid: it carries a foot like any ground,
at the carved height. Newton's collision pipeline (the strip preset's) reads the elevations every step and keeps
one field per env; the soil refuses MuJoCo Warp's own collision, which keeps one copy of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import torch
import warp as wp
from isaaclab.sensors import ContactSensorCfg

from oamt.grounds.base import (
    GroundCfg,
    Runtime,
    WorldHook,
    add_walls,
    at,
    push,
    require_flat_floor,
    require_standing,
)
from oamt.grounds.patch import Patch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from isaaclab.sensors import ContactSensor
    from newton import ModelBuilder

SENSOR = "soil_feet"  # the scene's contact sensor on the feet


@dataclass(frozen=True)
class SoilCfg(GroundCfg):
    """With an `edge`, it lies on the ground as a pile; without, a patch standing on the ground gets walls."""

    newton_only: ClassVar[bool] = True

    k: float = 3.0e5  # [Pa / m^n]
    n: float = 1.0
    max_sink: float = 0.07  # [m]
    drag: float = 0.0  # [N / (m depth * m/s)] on each foot below the undisturbed surface
    recovery: float = 0.0  # [m/s] the surface rises back toward its rest; 0 is plastic
    # [m] the surface slopes down to the floor over this distance from the sides: a pile
    edge: float = 0.0
    res: float = 0.02  # [m] grid spacing
    friction: float = 0.4
    color: tuple[float, float, float] = (0.80, 0.87, 0.97)
    foot_bodies: str = ".*FOOT"
    foot_radius: float = 0.03  # [m] spherical feet

    def grid(self, patch: Patch) -> tuple[int, int]:
        return round(patch.width / self.res) + 1, round(patch.length / self.res) + 1

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch) -> None:
        require_flat_floor(self, patch)
        if self.edge > 0.0:
            require_standing(self, patch)
        else:  # Newton pushes whatever reaches into a height field's side up onto its top
            add_walls(env_cfg, f"{patch.name}_soil", patch, self.contact_margin)
        sensor = ContactSensorCfg(prim_path=f"{{ENV_REGEX_NS}}/Robot/{self.foot_bodies}")
        setattr(env_cfg.scene, SENSOR, sensor)

    def world_hook(self, patch: Patch) -> WorldHook:
        """The height field, its base on the patch's floor; `SoilField` writes the surface."""

        def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
            import newton  # noqa: PLC0415

            nrow, ncol = self.grid(patch)
            cx, cy = patch.center
            field = newton.Heightfield(
                data=np.zeros((nrow, ncol), np.float32),
                nrow=nrow,
                ncol=ncol,
                hx=patch.length / 2,
                hy=patch.width / 2,
                min_z=0.0,
                max_z=patch.depth,
            )
            # the physics preset's contact, as every other shape's
            cfg = builder.default_shape_cfg.copy()
            cfg.mu = self.friction
            builder.add_shape_heightfield(
                xform=at(pos[0] + cx, pos[1] + cy, pos[2] + patch.z - patch.depth),
                heightfield=field,
                cfg=cfg,
                color=self.color,
                label=f"{patch.name}_soil",
            )

        return hook

    def start(self, env: ManagerBasedEnv, patch: Patch) -> Runtime:
        return SoilField(env, patch, self)


SNOW = SoilCfg()
MUD = SoilCfg(k=3.5e5, max_sink=0.06, drag=2000.0, friction=0.5, color=(0.33, 0.25, 0.19))
SNOW_PILE = replace(SNOW, edge=0.4)  # for a raised patch: no sides, sloped up from the ground
MUD_PILE = replace(MUD, edge=0.4)
# stiffer than snow (a standing ANYmal foot, ~150 N, sinks ~3 cm); a 3 cm print fills back in about a second
MEMORY_FOAM = SoilCfg(k=2.0e6, max_sink=0.05, recovery=0.03, friction=0.9, color=(0.62, 0.55, 0.78))


@wp.func
def bekker_sinkage(load: float, k: float, n: float, r: float, max_sink: float) -> float:
    """Sinkage [m] of a sphere of radius `r` carrying `load` [N] at p = k z^n, capped at `max_sink`.

    The pressure acts on the projected area of the sunk part, pi (2 r z - z^2) up to z = r and pi r^2 beyond, so
    the carried load grows monotonically with z and bisection finds where it equals `load`.
    """
    lo, hi = float(0.0), max_sink  # noqa: UP018  # a Warp variable, not a constant
    for _ in range(20):  # max_sink / 2^20: well below a micron
        z = 0.5 * (lo + hi)
        s = wp.min(z, r)
        if k * wp.pow(z, n) * wp.pi * (2.0 * r * s - s * s) < load:
            lo = z
        else:
            hi = z
    return hi


@wp.kernel
def carve(
    elevations: wp.array[float],
    offsets: wp.array[wp.int32],  # of each env's field in `elevations`
    feet: wp.array2d[wp.vec3],  # env frame
    load: wp.array2d[float],
    surface: wp.array2d[float],  # undisturbed, under each foot, over the base
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    nrow: int,
    ncol: int,
    depth: float,
    k: float,
    n: float,
    r: float,
    max_sink: float,
) -> None:
    """Sink each loaded foot's print at once to where the soil carries its load; prints never rise here."""
    env, foot = wp.tid()
    if load[env, foot] <= 0.0:
        return
    sink = bekker_sinkage(load[env, foot], k, n, r, max_sink)
    s = wp.min(sink, r)
    # the sunk cap's radius up to the foot's, plus a cell: the surface is interpolated between nodes
    radius = wp.sqrt(2.0 * r * s - s * s) + wp.max(dx, dy)
    # not below the base
    target = wp.max(surface[env, foot] - sink, 0.0) / depth
    p = feet[env, foot]
    # the cells of the print's bounding box
    c0 = wp.max(int(wp.ceil((p[0] - radius - x0) / dx)), 0)
    c1 = wp.min(int((p[0] + radius - x0) / dx), ncol - 1)
    r0 = wp.max(int(wp.ceil((p[1] - radius - y0) / dy)), 0)
    r1 = wp.min(int((p[1] + radius - y0) / dy), nrow - 1)
    for i in range(r0, r1 + 1):
        y = y0 + float(i) * dy - p[1]
        for j in range(c0, c1 + 1):
            x = x0 + float(j) * dx - p[0]
            if x * x + y * y < radius * radius:
                wp.atomic_min(elevations, offsets[env] + i * ncol + j, target)


@wp.kernel
def rise(
    elevations: wp.array[float],
    offsets: wp.array[wp.int32],
    rest: wp.array[float],
    step: float,
) -> None:
    """Raise every cell toward `rest` by at most `step`; an infinite step resets the field."""
    env, cell = wp.tid()
    i = offsets[env] + cell
    elevations[i] = wp.min(rest[cell], elevations[i] + step)


class SoilField(Runtime):
    """The soil surface of every env, kept in the height fields' elevations: carved under the feet, risen back."""

    def __init__(self, env: ManagerBasedEnv, patch: Patch, cfg: SoilCfg) -> None:
        from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

        from oamt.terrain.mujoco_contacts import prioritize_shapes  # noqa: PLC0415

        model = NewtonManager.get_model()
        assert model.heightfield_elevations is not None and model.heightfield_data is not None
        assert model.shape_heightfield_index is not None
        label = f"{patch.name}_soil"
        shapes = [
            i for i, s in enumerate(model.shape_label) if s == label or s.endswith(f"/{label}")
        ]
        assert model.shape_world is not None
        worlds = model.shape_world.numpy()[shapes]
        if not np.array_equal(worlds, np.arange(env.num_envs)):
            raise RuntimeError(
                f"expected one soil height field per env, in env order; got worlds {worlds}"
            )
        if getattr(NewtonManager._solver, "_use_mujoco_contacts", False):  # noqa: SLF001
            raise RuntimeError(
                "MuJoCo Warp's own collision keeps one copy of the height fields: use Newton's collision "
                "pipeline (use_mujoco_contacts=False)"
            )
        # else MuJoCo takes the feet's friction where it is larger
        prioritize_shapes(f"(^|/){label}$")
        self.cfg, self.patch, self.env = cfg, patch, env
        self.elevations = model.heightfield_elevations
        index = model.shape_heightfield_index.numpy()[shapes]
        self.offsets = torch.as_tensor(
            model.heightfield_data.numpy()["data_offset"][index],
            dtype=torch.int32,
            device=env.device,
        )
        self.robot = env.scene["robot"]
        self.feet, names = self.robot.find_bodies(cfg.foot_bodies)
        self.sensor = cast("ContactSensor", env.scene[SENSOR])
        self.sensor_feet, _ = self.sensor.find_bodies(names, preserve_order=True)
        nrow, ncol = cfg.grid(patch)
        (x0, y0, _), (x1, y1, _) = patch.bounds
        self.grid = (x0, y0, (x1 - x0) / (ncol - 1), (y1 - y0) / (nrow - 1), nrow, ncol)
        ys = torch.linspace(y0, y1, nrow, device=env.device)
        xs = torch.linspace(x0, x1, ncol, device=env.device)
        y, x = torch.meshgrid(ys, xs, indexing="ij")
        self.base = patch.z - patch.depth  # the height field's base, env frame
        # the undisturbed surface, as a fraction of the field's depth
        self.rest = ((patch.sloped_surface(x, y, cfg.edge) - self.base) / patch.depth).flatten()
        self.reset_at = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.reset(torch.arange(env.num_envs, device=env.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        self._rise(self.offsets[env_ids], math.inf)
        # until the next physics step the contacts are the ones from before the reset
        self.reset_at[env_ids] = self.env._sim_step_counter  # noqa: SLF001

    def update(self) -> None:
        cfg = self.cfg
        feet = self.robot.data.body_pos_w.torch[:, self.feet] - self.env.scene.env_origins[:, None]
        # the last physics step's, as the foot positions are; a foot on the ground around the patch carves nothing,
        # even where its print would reach in
        load = self.sensor.data.net_forces_w.torch[:, self.sensor_feet, 2].clamp(min=0.0)
        stepped = self.reset_at != self.env._sim_step_counter  # noqa: SLF001
        load = load * self.patch.contains(feet) * stepped[:, None]
        surface = self.patch.sloped_surface(feet[..., 0], feet[..., 1], cfg.edge)
        if cfg.recovery > 0.0:
            self._rise(self.offsets, cfg.recovery * self.env.step_dt / self.patch.depth)
        wp.launch(
            carve,
            dim=load.shape,
            inputs=[
                self.elevations,
                wp.from_torch(self.offsets),
                wp.from_torch(feet.contiguous(), dtype=wp.vec3),
                wp.from_torch(load),
                wp.from_torch(surface - self.base),
                *self.grid,
                self.patch.depth,
                cfg.k,
                cfg.n,
                cfg.foot_radius,
                cfg.max_sink,
            ],
            stream=wp.stream_from_torch(),
        )
        if cfg.drag > 0.0:
            depth = (surface + cfg.foot_radius - feet[..., 2]).clamp(0.0, cfg.max_sink)
            depth = depth * self.patch.contains(feet)
            vel = self.robot.data.body_lin_vel_w.torch[:, self.feet]
            push(self.robot, -cfg.drag * depth[..., None] * vel, self.feet)

    def _rise(self, offsets: torch.Tensor, step: float) -> None:
        wp.launch(
            rise,
            dim=(len(offsets), len(self.rest)),
            inputs=[self.elevations, wp.from_torch(offsets), wp.from_torch(self.rest), step],
            stream=wp.stream_from_torch(),
        )
