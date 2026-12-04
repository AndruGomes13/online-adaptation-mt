"""MDP terms the RWM tasks add to Isaac Lab's velocity task (upstream `mbrl/envs/mdp` and `velocity/mdp`)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

from oamt.terrain.mixed import MixedTerrainImporter
from oamt.terrain.mujoco_contacts import soft_tiles_like_physx
from oamt.terrain.tiles import TileTerrainImporter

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


# Stiffness feature log10(k) - 5 maps the DR levels (5e3 .. 5e5 N/m) to about [-1.3, 0.7]; rigid contact
# (k = 0) counts as 1e6 N/m, just above the stiffest level. Compliance 5e3 / k is 1 on the soft floor, 0 on rigid.
RIGID_EQUIVALENT_STIFFNESS = 1.0e6
LOG_STIFFNESS_OFFSET = 5.0
REFERENCE_STIFFNESS = 5.0e3
# the base mass event scales by [1/1.25, 1.25], so log(m / m0) / log(1.25) is in [-1, 1]
MASS_SCALE_RATIO = 1.25
COM_SCALE = 0.05  # [m], range of the base centre-of-mass randomization


class ground_and_body_factors(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """RMA's privileged env factors: ground compliance under each foot and the randomized base payload and CoM.

    Per env `2 * num_feet + 4` values: the two stiffness features of the tile under each foot (per step), the
    base mass ratio log(m / m0) / log(1.25), the base CoM offset / 5 cm. With `include_body=False` only the
    ground values.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        asset_cfg = cfg.params.get("asset_cfg") or SceneEntityCfg("robot")
        self.robot = cast(Articulation, env.scene[asset_cfg.name])
        terrain = env.scene.terrain
        if not isinstance(terrain, TileTerrainImporter | MixedTerrainImporter):
            raise TypeError(
                f"ground_and_body_factors needs the tile or Mixed ground, got {type(terrain).__name__}."
            )
        self.terrain = terrain
        self.foot_ids, _ = self.robot.find_bodies(
            cfg.params["foot_body_names"], preserve_order=True
        )
        self.base_id = self.robot.find_bodies(cfg.params["base_body_name"])[0][0]
        # nominal values: the observation manager is built before the startup events randomize the base
        self.default_mass = self.robot.data.body_mass.torch[:, self.base_id].clone()
        self.default_com = self.robot.data.body_com_pos_b.torch[:, self.base_id].clone()

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        foot_body_names: str | list[str],
        base_body_name: str,
        asset_cfg: SceneEntityCfg | None = None,
        include_body: bool = True,
    ) -> torch.Tensor:
        stiffness = self.terrain.stiffness_at(self.robot.data.body_pos_w.torch[:, self.foot_ids])
        rigid = stiffness <= 0.0
        log_stiffness = torch.where(
            rigid, math.log10(RIGID_EQUIVALENT_STIFFNESS), torch.log10(stiffness.clamp(min=1.0))
        )
        compliance = torch.where(rigid, 0.0, REFERENCE_STIFFNESS / stiffness.clamp(min=1.0))
        ground = [log_stiffness - LOG_STIFFNESS_OFFSET, compliance]
        if not include_body:
            return torch.cat(ground, dim=-1)
        mass_ratio = torch.log(self.robot.data.body_mass.torch[:, self.base_id] / self.default_mass)
        mass_offset = mass_ratio / math.log(MASS_SCALE_RATIO)
        com_offset = (
            self.robot.data.body_com_pos_b.torch[:, self.base_id] - self.default_com
        ) / COM_SCALE
        return torch.cat([*ground, mass_offset.unsqueeze(-1), com_offset], dim=-1)
