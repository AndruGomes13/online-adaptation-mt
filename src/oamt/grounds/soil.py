"""Snow, mud and memory foam: a Newton height field filling the patch, carved under each loaded foot.

After every env step a print sinks at once to the depth at which a Bekker pressure p = k z^n carries the foot's
load. Snow and mud are plastic: a print never rises again. Memory foam rises back toward its rest at `recovery`.
Mud also drags on the feet sunk into it. Between updates the surface is rigid: it carries a foot like any ground,
at the carved height. Newton's collision pipeline (the strip preset's) reads the elevations every step and keeps
one field per env; MuJoCo Warp's own collision shares one field across worlds, so with it the soil runs on one env
only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import torch
import warp as wp
from isaaclab.sensors import ContactSensorCfg

from oamt.grounds.base import GroundCfg, Runtime, WorldHook, at, push, require_flat_floor
from oamt.grounds.patch import Patch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from isaaclab.sensors import ContactSensor
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from newton import ModelBuilder

SENSOR = "soil_feet"  # the scene's contact sensor on the feet
MAX_CONTACTS = (
    1000  # per world: a foot touches several triangles of the field (~400 per world seen)
)


@dataclass(frozen=True)
class SoilCfg(GroundCfg):
    """With an `edge`, it can lie on the ground as a pile: a height field has no sides to step into."""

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
        sensor = ContactSensorCfg(prim_path=f"{{ENV_REGEX_NS}}/Robot/{self.foot_bodies}")
        setattr(env_cfg.scene, SENSOR, sensor)
        # MuJoCo Warp drops contacts past `nconmax` and constraint rows (4 per pyramidal contact) past `njmax`
        physics = cast("NewtonCfg", env_cfg.sim.physics)
        solver = cast("MJWarpSolverCfg", physics.solver_cfg)
        physics.solver_cfg = replace(
            solver,
            nconmax=max(solver.nconmax or 0, MAX_CONTACTS),
            njmax=max(solver.njmax, 4 * MAX_CONTACTS + 64),
        )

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
            builder.add_shape_heightfield(
                xform=at(pos[0] + cx, pos[1] + cy, pos[2] + patch.z - patch.depth),
                heightfield=field,
                cfg=newton.ModelBuilder.ShapeConfig(mu=self.friction),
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


def bekker_sinkage(load: torch.Tensor, cfg: SoilCfg) -> torch.Tensor:
    """Sinkage z [m] of a sphere of `cfg.foot_radius` carrying `load` [N] at p = k z^n, capped.

    The pressure acts on the projected area of the sunk part, pi (2 r z - z^2) up to z = r and pi r^2 beyond, so
    the carried load grows monotonically with z and bisection finds where it equals `load`.
    """
    lo, hi = torch.zeros_like(load), torch.full_like(load, cfg.max_sink)
    for _ in range(30):
        z = (lo + hi) / 2
        short = _carried(z, cfg) < load
        lo, hi = torch.where(short, z, lo), torch.where(short, hi, z)
    return torch.where(_carried(hi, cfg) <= load, hi, (lo + hi) / 2)


def settle(
    height: torch.Tensor, carve: torch.Tensor, rest: torch.Tensor, rise: float
) -> torch.Tensor:
    """The surface after a step: down at once to `carve` (inf: no foot), else up toward `rest` by at most `rise`."""
    return torch.minimum(torch.minimum(rest, carve), height + rise)


def print_radius(sink: torch.Tensor, cfg: SoilCfg) -> torch.Tensor:
    """Radius [m] of the print of a foot sunk `sink`: the sunk cap's up to the foot radius, then the foot's."""
    s = sink.clamp(0.0, cfg.foot_radius)
    return torch.sqrt(2 * cfg.foot_radius * s - s**2)


def _carried(z: torch.Tensor, cfg: SoilCfg) -> torch.Tensor:
    return cfg.k * z**cfg.n * math.pi * print_radius(z, cfg) ** 2


class SoilField(Runtime):
    """The soil surface of every env, carved under the feet and written into the height fields."""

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
        if len(shapes) != env.num_envs:
            raise RuntimeError(f"found {len(shapes)} soil height fields for {env.num_envs} envs")
        solver = NewtonManager._solver  # noqa: SLF001
        if getattr(solver, "_use_mujoco_contacts", False) and env.num_envs > 1:
            raise RuntimeError(
                "MuJoCo Warp's own collision shares env 0's soil with every env: use Newton's collision "
                "pipeline (use_mujoco_contacts=False) or one env"
            )
        prioritize_shapes(
            f"(^|/){label}$"
        )  # else MuJoCo takes the feet's friction where it is larger
        self.cfg, self.patch, self.env = cfg, patch, env
        self.elevations = wp.to_torch(model.heightfield_elevations)
        mjw = getattr(solver, "mjw_model", None)
        self.mj_elevations = None if mjw is None else wp.to_torch(mjw.hfield_data)
        nrow, ncol = cfg.grid(patch)
        index = model.shape_heightfield_index.numpy()[shapes]
        offsets = torch.as_tensor(model.heightfield_data.numpy()["data_offset"][index])
        self.index = (offsets[:, None] + torch.arange(nrow * ncol)).to(env.device)  # (envs, cells)
        self.robot = env.scene["robot"]
        self.feet, names = self.robot.find_bodies(cfg.foot_bodies)
        self.sensor = cast("ContactSensor", env.scene[SENSOR])
        self.sensor_feet, _ = self.sensor.find_bodies(names, preserve_order=True)
        (x0, y0, _), (x1, y1, _) = patch.bounds
        ys = torch.linspace(y0, y1, nrow, device=env.device)
        xs = torch.linspace(x0, x1, ncol, device=env.device)
        self.y, self.x = torch.meshgrid(ys, xs, indexing="ij")
        self.base = patch.z - patch.depth  # the height field's base, env frame
        # the undisturbed surface over the base
        self.rest = patch.sloped_surface(self.x, self.y, cfg.edge) - self.base
        # written in place only, so it stays a normal tensor however a rollout runs
        self.height = self.rest.expand(env.num_envs, nrow, ncol).clone()
        self._write()

    def reset(self, env_ids: torch.Tensor) -> None:
        self.height[env_ids] = self.rest
        self._write()

    def update(self) -> None:
        cfg = self.cfg
        # the last physics step's, as the foot positions are
        load = self.sensor.data.net_forces_w.torch[:, self.sensor_feet, 2].clamp(min=0.0)
        sink = bekker_sinkage(load, cfg)  # (envs, feet)
        feet = self.robot.data.body_pos_w.torch[:, self.feet] - self.env.scene.env_origins[:, None]
        # plus a cell: the surface is interpolated between nodes
        radius = print_radius(sink, cfg) + cfg.res
        dx = self.x - feet[..., 0, None, None]
        dy = self.y - feet[..., 1, None, None]
        # a foot on the ground around the patch carves nothing, even where its print would reach in
        loaded = (load > 0.0) & self.patch.contains(feet)
        inside = (dx**2 + dy**2 < radius[..., None, None] ** 2) & loaded[..., None, None]
        # undisturbed, under each foot
        surface = self.patch.sloped_surface(feet[..., 0], feet[..., 1], cfg.edge)
        floor = (surface - self.base - sink)[..., None, None]
        # not below the base
        carve = torch.where(inside, floor, torch.inf).amin(dim=1).clamp(min=0.0)
        settled = settle(self.height, carve, self.rest, cfg.recovery * self.env.step_dt)
        if not torch.equal(settled, self.height):
            self.height.copy_(settled)
            self._write()
        if cfg.drag > 0.0:
            depth = (surface + cfg.foot_radius - feet[..., 2]).clamp(0.0, cfg.max_sink)
            depth = depth * self.patch.contains(feet)
            vel = self.robot.data.body_lin_vel_w.torch[:, self.feet]
            push(self.robot, -cfg.drag * depth[..., None] * vel, self.feet)

    def _write(self) -> None:
        normalized = (self.height / self.patch.depth).flatten(1)
        self.elevations[self.index] = normalized
        if self.mj_elevations is not None:  # MuJoCo Warp's single copy, env 0's
            self.mj_elevations[: normalized.shape[1]] = normalized[0]
