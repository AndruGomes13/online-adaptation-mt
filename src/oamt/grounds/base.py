"""What every ground provides, and the helpers the grounds share.

A ground fills a `Patch` and builds whatever it needs inside or around it (walls, a slab), so the user only places
the patch: dug into the ground with its surface flush, or standing on top of it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import torch
import warp as wp
from isaaclab.managers import EventTermCfg, ManagerTermBase

from oamt.grounds.patch import Patch
from oamt.sand.mpm import PARTICLES_PER_AXIS, SandCfg, kinematic_box_cfg

if TYPE_CHECKING:  # the env classes and Newton's builder load USD, which must wait for Kit
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from isaaclab.sim.spawners.materials import RigidBodyMaterialFragment
    from newton import ModelBuilder

WorldHook = Callable[["ModelBuilder", int, np.ndarray, np.ndarray], None]
"""Adds to one Newton world: (builder, world index, world position, world quaternion xyzw).

The hooks place shapes by the world position only: the worlds must not be rotated.
"""


class Runtime:
    """A ground in a built env: reset per env, updated after every env step."""

    def reset(self, env_ids: torch.Tensor) -> None:
        pass

    def update(self) -> None:
        pass

    def surface_at(self, xy: torch.Tensor) -> torch.Tensor | None:
        """The ground's surface height [m] at env-frame points `xy` (envs, points, 2), NaN off the ground.

        None: the static height map (`oamt.terrain.heightmap`) already shows the ground.
        """
        return None


class GroundsTerm(ManagerTermBase):
    """Event term running the grounds of `params["grounds"]` ((GroundCfg, Patch) pairs) in a built env.

    Use it as an interval event every env step (`interval_range_s=(0, 0)`, `is_global_time=True`); Isaac Lab resets
    it per env. The grounds own the robot's permanent wrench: it is cleared before their updates, so no other term
    may use it. They start on first use: Newton's solver, which some need, does not exist yet while the managers are
    built.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self._runtimes: list[Runtime] | None = None

    @property
    def runtimes(self) -> list[Runtime]:
        if self._runtimes is None:
            grounds = cast("list[tuple[GroundCfg, Patch]]", self.cfg.params["grounds"])
            # the first reset may run in a rollout's inference mode; their tensors must outlive it
            with torch.inference_mode(False):
                self._runtimes = [g.start(self._env, patch) for g, patch in grounds]
        return self._runtimes

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = torch.arange(self.num_envs, device=self.device)
        ids = ids[slice(None) if env_ids is None else env_ids]
        for runtime in self.runtimes:
            runtime.reset(ids)

    def __call__(self, *args: object, **params: object) -> None:  # the params are read on first use
        self.robot.permanent_wrench_composer.reset()
        for runtime in self.runtimes:
            runtime.update()


def started_grounds(env: ManagerBasedEnv) -> list[Runtime]:
    """The grounds of the env's `GroundsTerm`, once started (by the first reset); none before or without one."""
    manager = getattr(env, "event_manager", None)
    if manager is None:
        return []
    for cfg in manager._mode_term_cfgs.get("interval", []):  # noqa: SLF001  # no public lookup of a class term
        if isinstance(cfg.func, GroundsTerm):
            return cfg.func._runtimes or []  # noqa: SLF001  # starting them here would be too early
    return []


@dataclass(frozen=True)
class GroundCfg:
    """A ground filling a `Patch`; this base one adds nothing.

    To put a ground into an env: `add` it to the env config, build the env inside
    `newton_hooks(world_hook(...), immovable_apart)` (on Newton only), and run it with a `GroundsTerm` event.
    """

    newton_only: ClassVar[bool] = False
    stands_on_floor: ClassVar[bool] = False  # the robot walks on the patch's floor, not its surface

    @property
    def contact_margin(self) -> float:
        """[m] of the colliders the ground adds and of the robot: one particle spacing of the default sand."""
        return SandCfg.voxel_size / PARTICLES_PER_AXIS

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch) -> None:
        """Add the ground to the env config; call it after every other rigid body of the scene is in."""

    def world_hook(self, patch: Patch) -> WorldHook | None:
        """Adds the ground to every Newton world while the env is built (see `newton_hooks`)."""
        return None

    def start(self, env: ManagerBasedEnv, patch: Patch) -> Runtime:
        return Runtime()


def on_newton(env_cfg: ManagerBasedEnvCfg) -> bool:
    from isaaclab_newton.physics import NewtonCfg  # noqa: PLC0415  # loads USD, which must wait for Kit

    return isinstance(env_cfg.sim.physics, NewtonCfg)


def require_flat_floor(ground: GroundCfg, patch: Patch) -> None:
    """Refuse a patch with a sloped floor (`floor_z`, the strip's ramps): `ground` rests on a flat one."""
    if patch.floor_z is not None:
        raise ValueError(f"{type(ground).__name__} needs a flat floor: the patch has ramps")


@contextlib.contextmanager
def newton_hooks(*hooks: WorldHook | None) -> Generator[None]:
    """Register `hooks` (None skipped) while the env is built: the Newton model is assembled then."""
    from isaaclab_newton.cloner import newton_builder_world_hook  # noqa: PLC0415

    with contextlib.ExitStack() as stack:
        for hook in hooks:
            if hook is not None:
                stack.enter_context(newton_builder_world_hook(hook))
        yield


def immovable_apart(builder: ModelBuilder, world: int, pos: np.ndarray, quat: np.ndarray) -> None:
    """World hook, after every other: the world's static and kinematic shapes never collide with one another.

    Ground boxes and height fields touch or reach into one another: hundreds of contacts per world that MuJoCo Warp
    drops, but only after counting them against `nconmax`. Collision group -1 collides with all groups but itself.
    """
    from newton import BodyFlags  # noqa: PLC0415

    assert world == builder.current_world, "a world hook runs inside its world"
    groups, shape = builder.shape_collision_group, builder.shape_count - 1
    while shape >= 0 and builder.shape_world[shape] == world:
        body = builder.shape_body[shape]
        if groups[shape] != 0 and (body < 0 or builder.body_flags[body] & BodyFlags.KINEMATIC):
            groups[shape] = -1
        shape -= 1


def at(x: float, y: float, z: float) -> wp.transform:
    return wp.transform((x, y, z), wp.quat(0.0, 0.0, 0.0, 1.0))


def push(robot: Articulation, force: torch.Tensor, body_ids: list[int] | None = None) -> None:
    """Add `force` [N, world frame] on the CoMs of `body_ids` (all bodies by default) for this step.

    The forces of every ground add up; `GroundsTerm` clears them before each step's updates.
    """
    robot.permanent_wrench_composer.add_forces_and_torques_index(
        forces=force, torques=torch.zeros_like(force), body_ids=body_ids, is_global=True
    )


def _box(
    env_cfg: ManagerBasedEnvCfg,
    prim: str,
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
    margin: float,
    material: list[RigidBodyMaterialFragment] | None = None,
    color: tuple[float, float, float] = (0.45, 0.45, 0.45),
) -> None:
    size = (upper[0] - lower[0], upper[1] - lower[1], upper[2] - lower[2])
    center = ((lower[0] + upper[0]) / 2, (lower[1] + upper[1]) / 2, (lower[2] + upper[2]) / 2)
    box = kinematic_box_cfg(
        f"{{ENV_REGEX_NS}}/{prim}", size, center, margin, physics_material=material, color=color
    )
    setattr(env_cfg.scene, prim, box)


def add_slab(
    env_cfg: ManagerBasedEnvCfg,
    prim: str,
    patch: Patch,
    margin: float,
    material: list[RigidBodyMaterialFragment] | None = None,
    color: tuple[float, float, float] = (0.45, 0.45, 0.45),
) -> None:
    """A static box filling `patch`, as `env_cfg.scene.<prim>`; its Newton labels match `/<prim>/`."""
    _box(env_cfg, prim, *patch.bounds, margin, material, color)


def add_walls(
    env_cfg: ManagerBasedEnvCfg, prim: str, patch: Patch, margin: float, thickness: float = 0.1
) -> None:
    """Static walls around `patch` up to its surface, on the ground under it, as `env_cfg.scene.<prim>_wall_*`.

    A dug patch gets none: the ground around it is its walls.
    """
    if patch.dug:
        return
    (x0, y0, z0), (x1, y1, z1) = patch.bounds
    t = thickness
    walls = {
        "x0": ((x0 - t, y0 - t, z0), (x0, y1 + t, z1)),
        "x1": ((x1, y0 - t, z0), (x1 + t, y1 + t, z1)),
        "y0": ((x0, y0 - t, z0), (x1, y0, z1)),
        "y1": ((x0, y1, z0), (x1, y1 + t, z1)),
    }
    for name, (lower, upper) in walls.items():
        _box(env_cfg, f"{prim}_wall_{name}", lower, upper, margin)


def require_standing(ground: GroundCfg, patch: Patch) -> None:
    """Refuse a dug patch for a pile (a surface sloping down to the floor at its sides): it stands on the ground."""
    if patch.dug:
        raise ValueError(
            f"{type(ground).__name__} with an edge is a pile: it stands on the ground, not dug in"
        )
