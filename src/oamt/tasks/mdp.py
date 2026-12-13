"""MDP terms the RWM tasks add to Isaac Lab's velocity task (upstream `mbrl/envs/mdp` and `velocity/mdp`)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

from oamt.terrain.mixed import MixedTerrainImporter
from oamt.terrain.mujoco_contacts import slippery_tiles_like_physx, soft_tiles_like_physx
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


ROBOT_PARTNERS = ["{ENV_REGEX_NS}/Robot/[^/]*"]
"""Filter partners of a contact sensor for `external_contact`: every body of the robot."""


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


def newton_tiles_like_physx(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
    """Startup event: on Newton, make the soft and slippery tiles behave like on PhysX.

    The soft tiles like PhysX's compliant contact, the slippery ones like its "min" friction. A no-op on other
    backends, without a terrain (the strip env) and on a ground with no soft or slippery tile.
    """
    from oamt.grounds.base import on_newton  # noqa: PLC0415  # loads USD, which must wait for Kit

    terrain = env.scene.terrain
    if terrain is None or not on_newton(env.cfg):
        return
    soft_tiles_like_physx(terrain.cfg.prim_path)
    slippery_tiles_like_physx(terrain.cfg.prim_path)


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
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        static = torch.empty(len(ids), device=env.device).uniform_(*static_friction_range)
        dynamic = torch.empty(len(ids), device=env.device).uniform_(*dynamic_friction_range)
        self.static[ids] = static
        self.dynamic[ids] = torch.minimum(dynamic, static)
        write_robot_friction(env, self.robot, ids, self.static[ids], self.dynamic[ids])


# the robot range (0.3, 1.2) maps to [-1, 1]; a slippery tile can take a foot below it
FRICTION_OFFSET, FRICTION_SCALE = 0.75, 0.45


class foot_friction(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """RMA's privileged friction factor: the contact's static, then dynamic friction under each foot (per step).

    The robot's own (`robot_friction`), capped by the slippery tile under the foot ("min"), as
    (mu - FRICTION_OFFSET) / FRICTION_SCALE: `2 * num_feet` values per env. Needs the Mixed ground and
    `robot_friction` as the `physics_material` event. PhysX only: on Newton's plain tiles MuJoCo takes the larger of
    the robot's friction and the ground's 1.0, which this does not report.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.terrain = cast(MixedTerrainImporter, env.scene.terrain)
        self.friction = cast(
            robot_friction, env.event_manager.get_term_cfg("physics_material").func
        )
        self.foot_ids, _ = self.friction.robot.find_bodies(
            cfg.params["foot_body_names"], preserve_order=True
        )

    def __call__(self, env: ManagerBasedRLEnv, foot_body_names: str | list[str]) -> torch.Tensor:
        ground = self.terrain.friction_at(
            self.friction.robot.data.body_pos_w.torch[:, self.foot_ids]
        )
        static = torch.minimum(self.friction.static.unsqueeze(-1), ground)
        dynamic = torch.minimum(self.friction.dynamic.unsqueeze(-1), ground)
        return (torch.cat([static, dynamic], dim=-1) - FRICTION_OFFSET) / FRICTION_SCALE


def write_robot_friction(
    env: ManagerBasedEnv,
    robot: Articulation,
    ids: torch.Tensor,
    static: torch.Tensor,
    dynamic: torch.Tensor,
) -> None:
    """Set every shape of the robots `ids` to their friction, as `randomize_rigid_body_material` writes it."""
    import warp as wp  # noqa: PLC0415

    from oamt.grounds.base import on_newton  # noqa: PLC0415  # loads USD, which must wait for Kit

    if on_newton(env.cfg):
        from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415
        from newton import ModelFlags  # noqa: PLC0415

        model = NewtonManager.get_model()
        mu = wp.to_torch(robot.root_view.get_attribute("shape_material_mu", model)[:, 0])
        mu[ids.to(mu.device)] = static.to(mu.device).unsqueeze(-1)
        NewtonManager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        return
    from isaaclab_ov import tensor_types as ovphysx_tt  # noqa: PLC0415

    # guarded upstream for older ovphysx wheels, so possibly missing to the type checker
    kind = ovphysx_tt.SHAPE_FRICTION_AND_RESTITUTION  # ty: ignore[possibly-missing-attribute]
    view = robot.root_view
    materials = wp.to_torch(
        view.get_attribute(kind)
    )  # (envs, shapes, [static, dynamic, restitution])
    rows = ids.to(materials.device)
    materials[rows, :, 0] = static.to(materials.device).unsqueeze(-1)
    materials[rows, :, 1] = dynamic.to(materials.device).unsqueeze(-1)
    # OVPhysX requires the full source buffer for indexed writes
    view.set_attribute(
        kind,
        wp.from_torch(materials.contiguous(), dtype=wp.float32),
        indices=wp.from_torch(rows.to(torch.int32)),
    )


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
