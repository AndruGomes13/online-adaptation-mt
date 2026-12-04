"""What every material provides, and the helpers the materials share."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp

from oamt.materials.patch import Patch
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


class Material:
    """A material in a built env: put back at the start of each batch, updated after every env step."""

    def reset(self) -> None:
        pass

    def update(self) -> None:
        pass

    def diverged(self) -> torch.Tensor | None:
        """Per env, whether the simulation of the material has blown up."""
        return None


@dataclass(frozen=True)
class MaterialCfg:
    """A ground filling a `Patch`; this base one adds nothing, leaving the patch a hole down to its floor.

    To put a material into an env: `add` it to the env config, build the env inside `newton_hook(world_hook(...))`
    on Newton, then `start` it and call the returned `Material`'s `reset` and `update` from the rollout loop.
    """

    flush: ClassVar[bool] = False  # lies on a floor at the surface: the patch must not be sunken
    fills_pit: ClassVar[bool] = (
        False  # fills the patch up to the surface: its sides must be straight walls
    )
    newton_only: ClassVar[bool] = False

    @property
    def contact_margin(self) -> float:
        """[m] of the colliders around the material and of the robot: one particle spacing of the default sand."""
        return SandCfg.voxel_size / PARTICLES_PER_AXIS

    def add(self, env_cfg: ManagerBasedEnvCfg, patch: Patch, newton: bool) -> None:
        """Add the material to the env config; call it after every rigid body of the scene is in."""

    def world_hook(self, patch: Patch) -> WorldHook | None:
        """Adds the material to every Newton world while the env is built (see `newton_hook`)."""
        return None

    def start(self, env: ManagerBasedEnv, patch: Patch, newton: bool) -> Material:
        return Material()


@dataclass(frozen=True)
class FlatCfg(MaterialCfg):
    """Rigid ground at the surface."""

    flush: ClassVar[bool] = True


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


def add_slab(
    env_cfg: ManagerBasedEnvCfg,
    prim: str,
    patch: Patch,
    margin: float,
    material: list[RigidBodyMaterialFragment],
    color: tuple[float, float, float],
) -> None:
    """A static box filling `patch` up to the surface, as `env_cfg.scene.<prim>`; its Newton labels match `/<prim>/`."""
    lower, upper = patch.bounds
    size = (upper[0] - lower[0], upper[1] - lower[1], upper[2] - lower[2])
    center = ((lower[0] + upper[0]) / 2, (lower[1] + upper[1]) / 2, (lower[2] + upper[2]) / 2)
    box = kinematic_box_cfg(f"{{ENV_REGEX_NS}}/{prim}", size, center, margin)
    box.spawn.physics_material = material
    box.spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    setattr(env_cfg.scene, prim, box)


class Hinges(Material):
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
