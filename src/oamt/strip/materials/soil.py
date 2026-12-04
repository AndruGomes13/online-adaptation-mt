"""Snow and mud: a Newton height field filling the pit, carved after every env step under each loaded foot.

A print deepens to the sinkage at which a Bekker pressure p = k z^n carries the foot's load, and never rises again.
Mud also drags on the feet sunk into it. Newton's collision pipeline (the strip preset's) reads the elevations
every step and keeps one field per env; MuJoCo Warp's own collision would share one field across worlds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import torch
import warp as wp
from isaaclab.sensors import ContactSensorCfg

from oamt.strip.materials.base import Material, MaterialCfg, WorldHook, at, over_pit, push

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import ContactSensor
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
    from newton import ModelBuilder

    from oamt.strip.layout import StripLayout

LABEL = "strip_soil"


@dataclass(frozen=True)
class SoilCfg(MaterialCfg):
    fills_pit: ClassVar[bool] = True
    newton_only: ClassVar[bool] = True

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

    def grid(self, layout: StripLayout) -> tuple[int, int]:
        return round(layout.pit_width / self.res) + 1, round(layout.pit_length / self.res) + 1

    def configure(
        self, env_cfg: LocomotionVelocityRoughEnvCfg, layout: StripLayout, newton: bool
    ) -> None:
        env_cfg.scene.contact_forces = ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{self.foot_bodies}",
            history_length=env_cfg.decimation,  # the load is averaged over the env step
        )

    def world_hook(self, layout: StripLayout) -> WorldHook:
        """The height field, its base on the pit floor; `SoilField` writes the surface."""

        def hook(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
            import newton  # noqa: PLC0415

            nrow, ncol = self.grid(layout)
            field = newton.Heightfield(
                data=np.zeros((nrow, ncol), np.float32),
                nrow=nrow,
                ncol=ncol,
                hx=layout.pit_length / 2,
                hy=layout.pit_width / 2,
                min_z=0.0,
                max_z=layout.pit_depth + self.headroom,
            )
            builder.add_shape_heightfield(
                xform=at(pos[0] + layout.pit_length / 2, pos[1], pos[2] - layout.pit_depth),
                heightfield=field,
                cfg=newton.ModelBuilder.ShapeConfig(mu=self.friction),
                color=self.color,
                label=LABEL,
            )

        return hook

    def start(self, env: ManagerBasedEnv, layout: StripLayout, newton: bool) -> Material:
        return SoilField(env, layout, self)


SNOW = SoilCfg()
MUD = SoilCfg(k=3.5e5, max_sink=0.06, drag=2000.0, friction=0.5, color=(0.33, 0.25, 0.19))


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


def print_radius(sink: torch.Tensor, cfg: SoilCfg) -> torch.Tensor:
    """Radius [m] of the print of a foot sunk `sink`: the sunk cap's up to the foot radius, then the foot's."""
    s = sink.clamp(0.0, cfg.foot_radius)
    return torch.sqrt(2 * cfg.foot_radius * s - s**2)


def _carried(z: torch.Tensor, cfg: SoilCfg) -> torch.Tensor:
    return cfg.k * z**cfg.n * math.pi * print_radius(z, cfg) ** 2


class SoilField(Material):
    """The soil surface of every env, carved under the feet and written into the height fields."""

    def __init__(self, env: ManagerBasedEnv, layout: StripLayout, cfg: SoilCfg) -> None:
        from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

        model = NewtonManager.get_model()
        assert model.heightfield_elevations is not None and model.heightfield_data is not None
        assert model.shape_heightfield_index is not None
        shapes = [i for i, label in enumerate(model.shape_label) if label.endswith(LABEL)]
        if len(shapes) != env.num_envs:
            raise RuntimeError(f"found {len(shapes)} soil height fields for {env.num_envs} envs")
        self.cfg, self.layout, self.env = cfg, layout, env
        self.top = layout.pit_depth + cfg.headroom
        self.elevations = wp.to_torch(model.heightfield_elevations)
        mjw = getattr(NewtonManager._solver, "mjw_model", None)  # noqa: SLF001
        self.mj_elevations = None if mjw is None else wp.to_torch(mjw.hfield_data)
        nrow, ncol = cfg.grid(layout)
        index = model.shape_heightfield_index.numpy()[shapes]
        offsets = torch.as_tensor(model.heightfield_data.numpy()["data_offset"][index])
        self.index = (offsets[:, None] + torch.arange(nrow * ncol)).to(env.device)  # (envs, cells)
        self.robot = env.scene["robot"]
        self.feet, names = self.robot.find_bodies(cfg.foot_bodies)
        self.sensor = cast("ContactSensor", env.scene["contact_forces"])
        self.sensor_feet, _ = self.sensor.find_bodies(names, preserve_order=True)
        ys = torch.linspace(-layout.pit_width / 2, layout.pit_width / 2, nrow, device=env.device)
        xs = torch.linspace(0.0, layout.pit_length, ncol, device=env.device)
        self.y, self.x = torch.meshgrid(ys, xs, indexing="ij")
        self.height = torch.full((env.num_envs, nrow, ncol), layout.pit_depth, device=env.device)
        self.reset()

    def reset(self) -> None:
        # a new tensor: once `update` ran under inference mode, `height` cannot be written in place
        self.height = torch.full_like(self.height, self.layout.pit_depth)
        self._write()
        if self.cfg.drag > 0.0:
            push(
                self.robot,
                torch.zeros(self.env.num_envs, len(self.feet), 3, device=self.env.device),
                self.feet,
            )

    def update(self) -> None:
        cfg = self.cfg
        forces = self.sensor.data.net_forces_w_history.torch[:, :, self.sensor_feet, 2]
        load = forces.mean(dim=1).clamp(min=0.0)
        sink = bekker_sinkage(load, cfg)  # (envs, feet)
        feet = self.robot.data.body_pos_w.torch[:, self.feet] - self.env.scene.env_origins[:, None]
        radius = (
            print_radius(sink, cfg) + cfg.res
        )  # plus a cell: the surface is interpolated between nodes
        dx = self.x - feet[..., 0, None, None]
        dy = self.y - feet[..., 1, None, None]
        inside = (dx**2 + dy**2 < radius[..., None, None] ** 2) & (load[..., None, None] > 0.0)
        floor = self.layout.pit_depth - sink[..., None, None]
        carved = torch.minimum(self.height, torch.where(inside, floor, torch.inf).amin(dim=1))
        if not torch.equal(carved, self.height):
            self.height = carved
            self._write()
        if cfg.drag > 0.0:
            depth = (cfg.foot_radius - feet[..., 2]).clamp(0.0, cfg.max_sink) * over_pit(
                self.layout, feet
            )
            vel = self.robot.data.body_lin_vel_w.torch[:, self.feet]
            push(self.robot, -cfg.drag * depth[..., None] * vel, self.feet)

    def _write(self) -> None:
        normalized = (self.height / self.top).flatten(1)
        self.elevations[self.index] = normalized
        if self.mj_elevations is not None:  # MuJoCo Warp's single copy, env 0's
            self.mj_elevations[: normalized.shape[1]] = normalized[0]
