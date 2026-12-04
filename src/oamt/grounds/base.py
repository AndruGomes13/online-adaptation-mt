"""What every ground provides, and the helpers the grounds share.

A ground fills a `Patch` and builds whatever it needs inside or around it (a floor, walls, a slab), so the user
only places the patch: dug into the ground with its surface flush, or standing on top of it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
import warp as wp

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
HINGE = "material_hinge"  # label suffix of the joints `Hinges` puts back


class Runtime:
    """A material in a built env: put back at the start of each batch, updated after every env step."""

    def reset(self) -> None:
        pass

    def update(self) -> None:
        pass

    def diverged(self) -> torch.Tensor | None:
        """Per env, whether the simulation of the material has blown up."""
        return None


@dataclass(frozen=True)
class GroundCfg:
    """A ground filling a `Patch`; this base one adds nothing.

    To put a ground into an env: `add` it to the env config, build the env inside `newton_hook(world_hook(...))`
    on Newton, then `start` it and call the returned `Runtime`'s `reset` and `update` from the rollout loop.
    """

    newton_only: ClassVar[bool] = False
    stands_on_floor: ClassVar[bool] = False  # the robot walks on the patch's floor, not its surface

    @property
    def contact_margin(self) -> float:
        """[m] of the colliders the ground adds and of the robot: one particle spacing of the default sand."""
        return SandCfg.voxel_size / PARTICLES_PER_AXIS

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch, newton: bool) -> None:
        """Add the ground to the env config; call it after every other rigid body of the scene is in."""

    def world_hook(self, patch: Patch) -> WorldHook | None:
        """Adds the ground to every Newton world while the env is built (see `newton_hook`)."""
        return None

    def start(self, env: ManagerBasedEnv, patch: Patch, newton: bool) -> Runtime:
        return Runtime()


def require_box(
    ground: GroundCfg, patch: Patch, sloped_floor: bool = False, sloped_edge: bool = False
) -> None:
    """Refuse a patch whose floor or surface profile `ground` cannot follow."""
    name = type(ground).__name__
    if patch.floor_z is not None and not sloped_floor:
        raise ValueError(f"{name} needs a flat floor: the patch has a floor profile (ramps)")
    if patch.edge > 0.0 and not sloped_edge:
        raise ValueError(f"{name} cannot slope its surface at the edges (patch.edge)")


@contextlib.contextmanager
def newton_hook(hook: WorldHook | None) -> Generator[None]:
    """Register `hook` while the env is built: the Newton model is assembled then."""
    if hook is None:
        yield
        return
    from isaaclab_newton.cloner import newton_builder_world_hook  # noqa: PLC0415

    with newton_builder_world_hook(hook):
        yield


def at(x: float, y: float, z: float) -> wp.transform:
    return wp.transform((x, y, z), wp.quat(0.0, 0.0, 0.0, 1.0))


def push(robot: Articulation, force: torch.Tensor, body_ids: list[int] | None = None) -> None:
    """Hold `force` [N, world frame] on the CoMs of `body_ids` (all bodies by default) until set again."""
    robot.permanent_wrench_composer.set_forces_and_torques_index(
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


def add_container(
    env_cfg: ManagerBasedEnvCfg, prim: str, patch: Patch, margin: float, thickness: float = 0.1
) -> None:
    """A static floor under `patch` and walls around it up to its surface, as `env_cfg.scene.<prim>_*`.

    All of it lies outside the patch, so where the patch is dug into solid ground it sits inside that ground.
    A patch whose surface slopes down to its floor at the edges (`patch.edge`) gets the floor only.
    """
    (x0, y0, z0), (x1, y1, z1) = patch.bounds
    t = thickness
    parts = {
        "floor": ((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0)),
        "wall_x0": ((x0 - t, y0 - t, z0), (x0, y1 + t, z1)),
        "wall_x1": ((x1, y0 - t, z0), (x1 + t, y1 + t, z1)),
        "wall_y0": ((x0, y0 - t, z0), (x1, y0, z1)),
        "wall_y1": ((x0, y1, z0), (x1, y1 + t, z1)),
    }
    if patch.edge > 0.0:
        parts = {"floor": parts["floor"]}
    for name, (lower, upper) in parts.items():
        _box(env_cfg, f"{prim}_{name}", lower, upper, margin)


class Hinges(Runtime):
    """Puts the hinged boards and seesaws of every env back at their start angle, at rest."""

    def __init__(self, env: ManagerBasedEnv) -> None:
        self.env = env

    def reset(self) -> None:
        from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

        model, state, n = NewtonManager.get_model(), NewtonManager.get_state_0(), self.env.num_envs
        joints = [j for j, label in enumerate(model.joint_label) if label.endswith(HINGE)]
        assert model.joint_q_start is not None and model.joint_qd_start is not None
        assert model.joint_articulation is not None and model.joint_q is not None
        assert state.joint_q is not None and state.joint_qd is not None
        q = torch.as_tensor(model.joint_q_start.numpy()[joints], device=self.env.device)
        qd = torch.as_tensor(model.joint_qd_start.numpy()[joints], device=self.env.device)
        wp.to_torch(state.joint_q)[q] = wp.to_torch(model.joint_q)[q]
        wp.to_torch(state.joint_qd)[qd] = 0.0
        articulations = model.joint_articulation.numpy()[joints].reshape(n, -1)
        NewtonManager.invalidate_fk(
            env_ids=wp.array(np.arange(n), dtype=wp.int32, device=self.env.device),
            articulation_ids=wp.array(articulations, dtype=wp.int32, device=self.env.device),
        )
