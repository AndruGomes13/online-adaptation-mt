"""MDP terms the RWM tasks add to Isaac Lab's velocity task (upstream `mbrl/envs/mdp` and `velocity/mdp`)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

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


ROBOT_PARTNERS = ["{ENV_REGEX_NS}/Robot/[^/]*"]
"""Filter partners of a contact sensor for `external_contact`: every body of the robot."""


def external_contact(
    env: ManagerBasedEnv, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Contact status of the sensor's bodies with anything but the robot itself, as `body_contact`.

    The sensor's filter partners must be the robot's own bodies (`ROBOT_PARTNERS`): their forces, in its force
    matrix, are taken off the net force. With a contact margin, Newton pushes the ANYmal-D's base and thighs apart
    before they touch, which PhysX, with none on the robot it trains, never does.
    """
    data = cast(ContactSensor, env.scene.sensors[sensor_cfg.name]).data
    net = data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    own = data.normal_force_matrix_w_history.torch[:, :, sensor_cfg.body_ids].sum(dim=3)
    return torch.max(torch.norm(net - own, dim=-1), dim=1)[0] > threshold


def external_illegal_contact(
    env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Isaac Lab's `illegal_contact` termination, by `external_contact`."""
    return external_contact(env, threshold, sensor_cfg).any(dim=1)


def undesired_contacts(
    env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Isaac Lab's `undesired_contacts` reward, by `external_contact`; its name is the one the imagined task knows."""
    return external_contact(env, threshold, sensor_cfg).sum(dim=1)


def body_planar_speed(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Horizontal speed [m/s] of the selected bodies in the world frame, one per body."""
    asset = cast(Articulation, env.scene[asset_cfg.name])
    return torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=-1)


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


# As legged_gym's 0.5-1.25, down to 0.3 like Isaac Lab's Spot. Ice (0.1) stays below, out of distribution.
STATIC_FRICTION_RANGE = (0.3, 1.2)
DYNAMIC_FRICTION_RANGE = (0.3, 1.0)


class robot_friction(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """Startup event: one static and one dynamic (at most the static) friction per robot, kept for RMA's env factors.

    PhysX only: MuJoCo takes the larger of it and the ground's 1.0.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self.robot = cast(Articulation, env.scene["robot"])
        # until the startup draw: the observation manager, built before it, only reads their shape
        self.static = torch.zeros(env.num_envs, device=env.device)
        self.dynamic = torch.zeros(env.num_envs, device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        static_friction_range: tuple[float, float],
        dynamic_friction_range: tuple[float, float],
    ) -> None:
        import warp as wp  # noqa: PLC0415

        from oamt.grounds.base import on_newton  # noqa: PLC0415  # loads USD, which must wait for Kit

        if on_newton(env.cfg):
            raise NotImplementedError("the ground's friction of 1.0 hides the robot's on Newton")
        from isaaclab_ov import tensor_types as ovphysx_tt  # noqa: PLC0415

        self.static.uniform_(*static_friction_range)
        self.dynamic.uniform_(*dynamic_friction_range).clamp_(max=self.static)
        # guarded upstream for older ovphysx wheels, so possibly missing to the type checker
        kind = ovphysx_tt.SHAPE_FRICTION_AND_RESTITUTION  # ty: ignore[possibly-missing-attribute]
        # (envs, shapes, [static, dynamic, restitution])
        materials = wp.to_torch(self.robot.root_view.get_attribute(kind))
        materials[..., 0] = self.static.to(materials.device).unsqueeze(-1)
        materials[..., 1] = self.dynamic.to(materials.device).unsqueeze(-1)
        self.robot.root_view.set_attribute(
            kind,
            wp.from_torch(materials.contiguous(), dtype=wp.float32),
            indices=wp.from_torch(
                torch.arange(env.num_envs, device=materials.device, dtype=torch.int32)
            ),
        )


def friction_factor(env: ManagerBasedRLEnv) -> torch.Tensor:
    """RMA's privileged friction: the robot's static and dynamic one, the training static range mapped to [-1, 1].

    Needs `robot_friction` as the `physics_material` event.
    """
    drawn = cast(robot_friction, env.event_manager.get_term_cfg("physics_material").func)
    low, high = STATIC_FRICTION_RANGE
    friction = torch.stack([drawn.static, drawn.dynamic], dim=-1)
    return (2 * friction - low - high) / (high - low)


# the base mass event scales by [1/1.25, 1.25], so log(m / m0) / log(1.25) is in [-1, 1]
MASS_SCALE_RATIO = 1.25
COM_SCALE = 0.05  # [m], range of the base centre-of-mass randomization


class body_factors(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """RMA's privileged payload: the base mass ratio log(m / m0) / log(1.25), then the base CoM offset / 5 cm."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.robot = cast(Articulation, env.scene["robot"])
        self.base_id = self.robot.find_bodies(cfg.params["base_body_name"])[0][0]
        # nominal values: the observation manager is built before the startup events randomize the base
        self.default_mass = self.robot.data.body_mass.torch[:, self.base_id].clone()
        self.default_com = self.robot.data.body_com_pos_b.torch[:, self.base_id].clone()

    def __call__(self, env: ManagerBasedRLEnv, base_body_name: str) -> torch.Tensor:
        mass_ratio = torch.log(self.robot.data.body_mass.torch[:, self.base_id] / self.default_mass)
        com = self.robot.data.body_com_pos_b.torch[:, self.base_id]
        return torch.cat(
            [
                mass_ratio.unsqueeze(-1) / math.log(MASS_SCALE_RATIO),
                (com - self.default_com) / COM_SCALE,
            ],
            dim=-1,
        )
