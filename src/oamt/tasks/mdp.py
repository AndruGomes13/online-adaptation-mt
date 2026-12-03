"""MDP terms the RWM tasks add to Isaac Lab's velocity task (upstream `mbrl/envs/mdp` and `velocity/mdp`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from oamt.terrain.mujoco_contacts import soft_tiles_like_physx

if TYPE_CHECKING:  # importing the env classes loads USD, which must wait for Kit on Isaac Sim
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def body_contact(
    env: ManagerBasedEnv, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Contact status of the sensor's bodies."""
    contact_sensor = cast(ContactSensor, env.scene.sensors[sensor_cfg.name])
    # normal forces, as Isaac Lab 3's own base-contact termination and undesired-contact reward read them
    net_contact_forces = contact_sensor.data.net_normal_forces_w_history.torch
    return (
        torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0]
        > threshold
    )


def joint_pos_stand_still(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize joint position error from default while the command is below the threshold."""
    asset = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
    command = cast(torch.Tensor, torch.norm(env.command_manager.get_command(command_name), dim=1))
    joint_pos = cast(torch.Tensor, asset.data.joint_pos.torch)
    default_joint_pos = cast(torch.Tensor, asset.data.default_joint_pos.torch)
    return torch.sum(torch.abs(joint_pos - default_joint_pos), dim=1) * (command < threshold)


class SampleUniformVelocityCommand(UniformVelocityCommand):
    """Velocity command that can also sample commands for imagination envs, which have no simulator state."""

    def sample_command(self, num_envs: int) -> torch.Tensor:
        r = torch.empty(num_envs, device=self.device)
        vel_command_b = torch.zeros(num_envs, 3, device=self.device)
        vel_command_b[:, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        vel_command_b[:, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        vel_command_b[:, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
        return vel_command_b


def newton_soft_tiles(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
    """Startup event: on Newton, make the soft tiles behave like PhysX's compliant contact.

    A no-op on other backends, without a terrain (the strip env) and on a ground with no soft tile.
    """
    from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415  # loads USD, which must wait for Kit

    terrain = env.scene.terrain
    manager = env.sim.physics_manager  # a class on some backends, an instance on others
    if terrain is None or not issubclass(
        manager if isinstance(manager, type) else type(manager), NewtonManager
    ):
        return
    soft_tiles_like_physx(terrain.cfg.prim_path)
