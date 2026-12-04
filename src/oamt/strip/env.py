"""Strip-crossing env: a training task's ANYmal-D set up to walk one constant-speed crossing per env."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ObservationGroupCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_newton.sim.schemas import NewtonCollisionCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_tasks.utils import resolve_task_config

from oamt.sand.mpm import SandCfg
from oamt.strip.layout import StripLayout
from oamt.strip.materials import SoilCfg
from oamt.strip.scene import Ground, add_strip

if TYPE_CHECKING:  # importing the env classes loads USD, which must wait for Kit on Isaac Sim
    from isaaclab.envs import ManagerBasedEnv

ROBOT_PRIMS = r"/World/envs/env_.*/Robot"


class StripVelocityCommand(UniformVelocityCommand):
    """Constant forward speed per env, heading held at 0 (+x)."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        self._speeds = torch.zeros(env.num_envs, device=env.device)
        super().__init__(cfg, env)

    def set_speeds(self, speeds: Sequence[float]) -> None:
        """Takes effect at the next reset."""
        self._speeds[:] = torch.as_tensor(speeds, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        self.vel_command_b[env_ids, 0] = self._speeds[env_ids]
        self.vel_command_b[env_ids, 1:] = 0.0
        self.heading_target[env_ids] = 0.0
        self.is_heading_env[env_ids] = True
        self.is_standing_env[env_ids] = False


@configclass
class StripVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = StripVelocityCommand


def build_env_cfg(
    task: str,
    layout: StripLayout,
    sand: SandCfg,
    ground: Ground,
    num_envs: int,
    episode_length_s: float,
    physics: str = "newton_mjwarp",
) -> tuple[LocomotionVelocityRoughEnvCfg, RslRlOnPolicyRunnerCfg]:
    """The env and agent configs of `task`, with its robot on the strip of `layout` and the given `ground`."""
    env_cfg, agent_cfg = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}"]
    )

    scene = env_cfg.scene
    scene.num_envs = num_envs
    scene.env_spacing = layout.total_length + 1.0
    # the strip boxes are the ground; the height scanner is unused and couplers reject contact sensors
    scene.terrain = scene.height_scanner = scene.contact_forces = None
    if ground in (
        "snow",
        "mud",
    ):  # the soil is carved under the feet's load, averaged over the env step
        scene.contact_forces = ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{SoilCfg.foot_bodies}",
            history_length=env_cfg.decimation,
        )

    robot = scene.robot
    robot.init_state.pos = (layout.spawn_x, 0.0, robot.init_state.pos[2])
    robot.spawn.make_uninstanceable = True  # so the collision margin reaches every collider
    robot.spawn.collision_props = [
        sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        NewtonCollisionCfg(contact_margin=sand.particle_spacing, contact_gap=0.0),
    ]

    command = env_cfg.commands.base_velocity
    env_cfg.commands.base_velocity = StripVelocityCommandCfg(
        asset_name=command.asset_name,
        resampling_time_range=(1.0e6, 1.0e6),
        rel_standing_envs=0.0,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=command.heading_control_stiffness,
        ranges=command.ranges,
    )

    # only the policy observation is needed; the other groups read the contact sensor
    for name, group in list(vars(env_cfg.observations).items()):
        if isinstance(group, ObservationGroupCfg) and name != "policy":
            setattr(env_cfg.observations, name, None)
    events = env_cfg.events
    events.add_base_mass = events.base_com = None
    events.base_external_force_torque = events.push_robot = None
    events.reset_base.params["pose_range"] = {"y": (-0.05, 0.05), "yaw": (-0.05, 0.05)}
    events.reset_base.params["velocity_range"] = {}
    for name in list(vars(env_cfg.rewards)):
        setattr(env_cfg.rewards, name, None)
    env_cfg.terminations.base_contact = None
    env_cfg.curriculum.terrain_levels = None
    env_cfg.episode_length_s = episode_length_s

    add_strip(scene, env_cfg.sim, layout, sand, ground, [ROBOT_PRIMS])
    if ground == "gravel" and not physics.startswith("newton"):
        # PhysX allows 64K materials in all, so one per stone runs out at ~25 envs; Newton resolves
        # materials per env and cannot share one outside it
        for stone in scene.gravel.rigid_objects.values():
            stone.spawn.physics_material_path = "/World/Materials/gravel"
    return env_cfg, agent_cfg
