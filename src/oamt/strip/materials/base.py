"""What every strip material provides, and the helpers the materials share."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp

from oamt.sand.mpm import PARTICLES_PER_AXIS, SandCfg

if TYPE_CHECKING:  # the env classes and Newton's builder load USD, which must wait for Kit
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sim.spawners.materials import RigidBodyMaterialFragment
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
    from newton import ModelBuilder

    from oamt.strip.layout import StripLayout

WorldHook = Callable[["ModelBuilder", int, np.ndarray, np.ndarray], None]
"""Adds to one Newton world: (builder, world index, world position, world quaternion xyzw).

The hooks place shapes by the world position only: the strip's worlds are not rotated.
"""
ROBOT_PRIMS = r"/World/envs/env_.*/Robot"
GROUND_PRIMS = r"/World/envs/env_.*/Ground.*"  # every rigid box of the strip
PIT_FLOOR = r"/GroundPitFloor/"  # Newton shape label of the pit floor
HINGE = "strip_hinge"  # label suffix of the joints `Hinges` puts back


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
    """A ground in the strip pit; this base one leaves the pit empty."""

    flush: ClassVar[bool] = False  # lies on the pit flush with the runways
    fills_pit: ClassVar[bool] = False  # up to the runways, so it needs a straight-walled pit
    newton_only: ClassVar[bool] = False

    @property
    def contact_margin(self) -> float:
        """[m] of the strip boxes and the robot: one particle spacing of the default sand, on every ground."""
        return SandCfg.voxel_size / PARTICLES_PER_AXIS

    def configure(
        self, env_cfg: LocomotionVelocityRoughEnvCfg, layout: StripLayout, newton: bool
    ) -> None:
        """Change the env config, once the strip is in the scene."""

    def world_hook(self, layout: StripLayout) -> WorldHook | None:
        """Adds the material to every Newton world while the env is built (see `newton_hook`)."""
        return None

    def start(self, env: ManagerBasedEnv, layout: StripLayout, newton: bool) -> Material:
        return Material()


@dataclass(frozen=True)
class FlatCfg(MaterialCfg):
    """No pit: the strip is flat."""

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


def over_pit(layout: StripLayout, pos: torch.Tensor) -> torch.Tensor:
    """Whether the points `pos` (env frame, [..., 3]) lie above the pit."""
    x, y = pos[..., 0], pos[..., 1]
    return (x > 0.0) & (x < layout.pit_length) & (y.abs() < layout.pit_width / 2)


def push(robot: Articulation, force: torch.Tensor, body_ids: list[int] | None = None) -> None:
    """Hold `force` [N, world frame] on the CoMs of `body_ids` (all bodies by default) until set again."""
    robot.permanent_wrench_composer.set_forces_and_torques_index(
        forces=force, torques=torch.zeros_like(force), body_ids=body_ids, is_global=True
    )


def set_pit_floor(
    env_cfg: LocomotionVelocityRoughEnvCfg,
    material: list[RigidBodyMaterialFragment],
    color: tuple[float, float, float],
) -> None:
    spawn = getattr(env_cfg.scene, "ground_pit_floor").spawn  # noqa: B009  # added by `add_strip`
    spawn.physics_material = material
    spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)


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
