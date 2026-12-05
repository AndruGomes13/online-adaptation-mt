"""The strip-crossing task: a benchmark policy's ANYmal-D walking one constant-speed crossing per episode.

`StripEnvCfg.strip` sets the strip, its ground and the commanded speeds; `oamt.strip.crossing_env.StripEnv` builds
them and tracks each crossing, whose outcome ends the episode (`StripTerminationsCfg`). `strip_task` puts the policy
of any velocity task on the strip.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.velocity_env_cfg import EventsCfg, RoughPhysicsCfg

from oamt.grounds.base import GroundsTerm
from oamt.sand.mdp import reset_sand_history
from oamt.strip import mdp
from oamt.strip.layout import StripLayout
from oamt.strip.scene import Ground
from oamt.tasks.anymal_d.bench import BenchFlatEnvCfg

if TYPE_CHECKING:  # importing the env classes loads USD, which must wait for Kit on Isaac Sim
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

    _VelocityEnvCfg = LocomotionVelocityRoughEnvCfg
else:
    # a dataclass base would bring its field defaults along and override the task's
    _VelocityEnvCfg = object


class StripVelocityCommand(UniformVelocityCommand):
    """Constant forward speed per env, heading held at 0 (+x)."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        # cycled over the envs, from the first sampling on
        speeds = cast("StripEnvCfg", env.cfg).strip.speeds
        n = env.num_envs
        self.speeds = torch.tensor([speeds[i % len(speeds)] for i in range(n)], device=env.device)
        super().__init__(cfg, env)

    def set_speeds(self, speeds: Sequence[float]) -> None:
        """Takes effect at the next reset."""
        self.speeds[:] = torch.as_tensor(speeds, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        self.vel_command_b[env_ids, 0] = self.speeds[env_ids]
        self.vel_command_b[env_ids, 1:] = 0.0
        self.heading_target[env_ids] = 0.0
        self.is_heading_env[env_ids] = True
        self.is_standing_env[env_ids] = False


@configclass
class StripVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = StripVelocityCommand


@configclass
class StripCfg:
    """The strip, its ground and the crossings; set these (or `env.strip.<field>=...` overrides) before building.

    A sand ground swaps `sim.physics` for the MPM coupler when the env is built (`add_sand`), so `physics=` does
    not change it and a dumped config shows the rigid solver.
    """

    ground: Ground = "flat"
    pit_length: float = 2.0
    pit_width: float = 1.2
    pit_depth: float = 0.10
    ramp_length: float = 0.3
    side_ramp_length: float = 0.0
    spawn_gap: float = 1.5
    finish_margin: float = 0.5
    elevated: bool = False  # the ground stands on the runways instead of filling a dug pit
    speeds: list[float] = [0.5]  # [m/s] commanded per env, cycled over the envs
    max_time: float = 30.0  # [s] cap on a crossing's timeout

    def layout(self) -> StripLayout:
        return StripLayout(
            pit_length=self.pit_length,
            pit_width=self.pit_width,
            pit_depth=self.pit_depth,
            ramp_length=self.ramp_length,
            side_ramp_length=self.side_ramp_length,
            spawn_gap=self.spawn_gap,
            finish_margin=self.finish_margin,
            elevated=self.elevated,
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
class StripEventsCfg(EventsCfg):
    reset_sand_history = EventTerm(func=reset_sand_history, mode="reset")
    # every env step; `StripEnv` sets its params
    grounds = EventTerm(
        func=GroundsTerm,  # ty: ignore[invalid-argument-type]  # a class term, typed as a function
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"grounds": [], "newton": False},
    )


@configclass
class Strip(_VelocityEnvCfg):
    """Mixed into a velocity task's env config: its policy (observations and actuators) on the strip, on Newton."""

    strip: StripCfg = StripCfg()
    events: StripEventsCfg = StripEventsCfg()
    terminations: StripTerminationsCfg = StripTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        physics = self.sim.physics
        assert isinstance(physics, RoughPhysicsCfg)
        physics.default = physics.newton_mjwarp  # the rough preset's MuJoCo-Warp settings
        scene = self.scene
        # the strip boxes are the ground; the height scanner is unused and couplers reject contact sensors
        scene.terrain = scene.height_scanner = scene.contact_forces = None
        # so the collision margin reaches every collider
        scene.robot.spawn.make_uninstanceable = True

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


@configclass
class StripEnvCfg(Strip, BenchFlatEnvCfg):
    """The flat benchmark task on the strip."""


def strip_task(task: str) -> str:
    """`task` if it is a strip task, else `<task>-Strip`, registered with `task`'s env config on the strip."""
    spec = gym.spec(task)
    module, name = spec.kwargs["env_cfg_entry_point"].split(":")
    base = getattr(importlib.import_module(module), name)
    if issubclass(base, Strip):
        return task
    if f"{task}-Strip" not in gym.registry:
        gym.register(
            id=f"{task}-Strip",
            entry_point="oamt.strip.crossing_env:StripEnv",
            disable_env_checker=True,
            kwargs={
                **spec.kwargs,
                "env_cfg_entry_point": configclass(type(f"Strip{name}", (Strip, base), {})),
            },
        )
    return f"{task}-Strip"
