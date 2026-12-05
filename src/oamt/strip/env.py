"""The strip-crossing task: a benchmark policy's ANYmal-D walking one constant-speed crossing per episode.

`StripEnvCfg.strip` sets the strip, its ground and the commanded speeds; `oamt.strip.crossing_env.StripEnv` builds
them and tracks each crossing, whose outcome ends the episode (`StripTerminationsCfg`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ObservationGroupCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

from oamt.sand.mpm import SandCfg
from oamt.strip import mdp
from oamt.strip.layout import StripLayout
from oamt.strip.scene import Ground, strip_sand_cfg
from oamt.tasks.anymal_d.bench import BenchFlatEnvCfg

if TYPE_CHECKING:  # importing the env classes loads USD, which must wait for Kit on Isaac Sim
    from isaaclab.envs import ManagerBasedEnv


class StripVelocityCommand(UniformVelocityCommand):
    """Constant forward speed per env, heading held at 0 (+x)."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        self._speeds = torch.zeros(env.num_envs, device=env.device)
        super().__init__(cfg, env)

    @property
    def speeds(self) -> torch.Tensor:
        return self._speeds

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


@configclass
class StripCfg:
    """The strip, its ground and the crossings; set these (or `env.strip.<field>=...` overrides) before building."""

    ground: Ground = "flat"
    pit_length: float = 2.0
    pit_width: float = 1.2
    pit_depth: float = 0.10
    ramp_length: float = 0.3
    side_ramp_length: float = 0.0
    spawn_gap: float = 1.5
    finish_margin: float = 0.5
    sand_friction: float = SandCfg.friction
    sand_density: float = SandCfg.density
    sand_voxel_size: float = SandCfg.voxel_size
    speeds: list[float] = [0.5]  # [m/s] commanded per env, cycled over the envs
    max_time: float = 30.0  # [s] a crossing is stuck after min(3 x its walking time, max_time)

    def layout(self) -> StripLayout:
        return StripLayout(
            pit_length=self.pit_length,
            pit_width=self.pit_width,
            pit_depth=self.pit_depth,
            ramp_length=self.ramp_length,
            side_ramp_length=self.side_ramp_length,
            spawn_gap=self.spawn_gap,
            finish_margin=self.finish_margin,
        )

    def sand(self, layout: StripLayout) -> SandCfg:
        return strip_sand_cfg(
            layout,
            voxel_size=self.sand_voxel_size,
            friction=self.sand_friction,
            density=self.sand_density,
        )


@configclass
class StripTerminationsCfg:
    """The outcome of a crossing ends its episode; crossing and getting stuck are not failures."""

    crossed = DoneTerm(func=mdp.crossing_outcome, params={"outcome": "crossed"}, time_out=True)
    fell = DoneTerm(func=mdp.crossing_outcome, params={"outcome": "fell"})
    veered = DoneTerm(func=mdp.crossing_outcome, params={"outcome": "veered"})
    stuck = DoneTerm(func=mdp.crossing_outcome, params={"outcome": "stuck"}, time_out=True)
    diverged = DoneTerm(func=mdp.crossing_outcome, params={"outcome": "diverged"})


@configclass
class StripEnvCfg(BenchFlatEnvCfg):
    """The flat benchmark task (the policy's observations and actuators) on the strip, on Newton by default."""

    strip: StripCfg = StripCfg()
    terminations: StripTerminationsCfg = StripTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        physics = self.sim.physics
        assert isinstance(physics, RoughPhysicsCfg)
        physics.default = physics.newton_mjwarp  # the rough preset's MuJoCo-Warp settings
        scene = self.scene
        # the strip boxes are the ground; the height scanner is unused and couplers reject contact sensors
        scene.terrain = scene.height_scanner = scene.contact_forces = None
        scene.robot.spawn.make_uninstanceable = (
            True  # so the collision margin reaches every collider
        )

        command = self.commands.base_velocity
        self.commands.base_velocity = StripVelocityCommandCfg(
            asset_name=command.asset_name,
            resampling_time_range=(1.0e6, 1.0e6),
            rel_standing_envs=0.0,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=command.heading_control_stiffness,
            ranges=command.ranges,
        )
        # only the policy observation is needed; the other groups read the contact sensor
        for name, group in list(vars(self.observations).items()):
            if isinstance(group, ObservationGroupCfg) and name != "policy":
                setattr(self.observations, name, None)
        events = self.events
        events.add_base_mass = events.base_com = None
        events.base_external_force_torque = events.push_robot = None
        events.reset_base.params["pose_range"] = {"y": (-0.05, 0.05), "yaw": (-0.05, 0.05)}
        events.reset_base.params["velocity_range"] = {}
        for name in list(vars(self.rewards)):
            setattr(self.rewards, name, None)
        self.curriculum.terrain_levels = None
