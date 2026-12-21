"""What walking costs the robot: the power of its joints and how much its loaded feet slide."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from isaaclab.utils.math import quat_apply

from oamt.grounds.soil import foot_of

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import ContactSensor

LOADED = 1.0  # [N] normal force of a foot on the ground


def joint_power(robot: Articulation) -> torch.Tensor:
    """Sum of |torque x speed| over the joints [W]: braking costs too."""
    data = robot.data
    return (data.applied_torque.torch * data.joint_vel.torch).abs().sum(dim=1)


class FootSlip:
    """Speed at which each robot's loaded feet slide [m/s], summed over the feet.

    Read at the foot's lowest point, so a foot that rolls without sliding has none. Needs the `contact_forces` sensor.
    """

    def __init__(self, env: ManagerBasedEnv) -> None:
        foot = foot_of(env.cfg)
        self.robot = cast("Articulation", env.scene["robot"])
        self.sensor = cast("ContactSensor", env.scene["contact_forces"])
        self.feet, names = self.robot.find_bodies(foot.bodies)
        self.sensor_feet, _ = self.sensor.find_sensors(names, preserve_order=True)
        self.offset = torch.tensor(foot.offset, device=env.device)
        self.down = torch.tensor((0.0, 0.0, -foot.radius), device=env.device)

    def __call__(self) -> torch.Tensor:
        data, feet = self.robot.data, self.feet
        quat = data.body_link_quat_w.torch[:, feet]
        arm = quat_apply(quat, self.offset.expand(*quat.shape[:2], 3)) + self.down
        spin = torch.cross(data.body_link_ang_vel_w.torch[:, feet], arm, dim=-1)
        velocity = data.body_link_lin_vel_w.torch[:, feet] + spin
        force = self.sensor.data.net_normal_forces_w.torch[:, self.sensor_feet]
        return (velocity[..., :2].norm(dim=-1) * (force.norm(dim=-1) > LOADED)).sum(dim=1)
