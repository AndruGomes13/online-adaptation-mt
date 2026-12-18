"""The strip-crossing task: a benchmark policy's robot walking one constant-speed crossing per episode.

`Strip.strip` sets the strip and its ground; `oamt.strip.crossing_env.StripEnv` builds them and tracks each
crossing, whose outcome ends the episode (`StripTerminationsCfg`). `Walk` is what the strip shares with the course
(`oamt.course`): the policy's robot walking straight ahead at a constant speed over grounds. `strip_task` puts the
policy of any velocity task on the strip.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import torch
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import SensorBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    EventsCfg,
    RoughPhysicsCfg,
    TerminationsCfg,
)

from oamt.grounds.base import GroundsTerm
from oamt.sand.mdp import reset_sand_history
from oamt.strip import mdp
from oamt.strip.layout import LONG_STRIP, MATERIAL_STRIP, PITS, StripLayout
from oamt.strip.scene import Ground
from oamt.tasks.anymal_d.bench import BenchFlatEnvCfg
from oamt.tasks.g1 import bench as g1
from oamt.tasks.perception import add_perception
from oamt.tasks.rma import add_history

if TYPE_CHECKING:  # importing the env classes loads USD, which must wait for Kit on Isaac Sim
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

    _VelocityEnvCfg = LocomotionVelocityRoughEnvCfg
else:
    # a dataclass base would bring its field defaults along and override the task's
    _VelocityEnvCfg = object


STRIP_ENV = "oamt.strip.crossing_env:StripEnv"


class StripVelocityCommand(UniformVelocityCommand):
    """Constant forward speed per env, heading held at 0 (+x), or steered back to the centreline (y = 0).

    `heading_integral_gain` adds an integral term to Isaac Lab's proportional heading loop, which alone leaves a
    turning policy at a steady heading error. `lookahead` aims at the centreline that far ahead (pure pursuit),
    which also takes back a sideways offset. With both on, ki <= kp^2 (kp: `heading_control_stiffness`) is stable
    at any speed.
    """

    cfg: StripVelocityCommandCfg

    def __init__(self, cfg: StripVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        # cycled over the envs, from the first sampling on
        speeds, n = cfg.speeds, env.num_envs
        self.speeds = torch.tensor(
            [speeds[i % len(speeds)] for i in range(n)], dtype=torch.float, device=env.device
        )
        self.heading_integral = torch.zeros(n, device=env.device)
        super().__init__(cfg, env)

    def set_speeds(self, speeds: Sequence[float]) -> None:
        """Takes effect at the next reset."""
        self.speeds[:] = torch.as_tensor(speeds, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        self.vel_command_b[env_ids, 0] = self.speeds[env_ids]
        self.vel_command_b[env_ids, 1:] = 0.0
        self.heading_target[env_ids] = 0.0
        self.heading_integral[env_ids] = 0.0
        self.is_heading_env[env_ids] = True
        self.is_standing_env[env_ids] = False

    def _update_command(self) -> None:
        cfg = self.cfg
        if cfg.lookahead > 0.0:
            # env frames are only shifted, so the world heading is the env frame's
            y = self.robot.data.root_pos_w.torch[:, 1] - self._env.scene.env_origins[:, 1]
            self.heading_target[:] = torch.atan(-y / cfg.lookahead)
        if cfg.heading_integral_gain <= 0.0:
            super()._update_command()
            return
        # every strip env is a heading env and none stands (`_resample_command`)
        error = wrap_to_pi(self.heading_target - self.robot.data.heading_w.torch)
        self.vel_command_b[:, 2] = heading_pi(
            error,
            self.heading_integral,
            self._env.step_dt,
            cfg.heading_control_stiffness,
            cfg.heading_integral_gain,
            cfg.ranges.ang_vel_z,
        )


def heading_pi(
    error: torch.Tensor,
    integral: torch.Tensor,
    dt: float,
    kp: float,
    ki: float,
    yaw_rate: tuple[float, float],
    integrate: torch.Tensor | None = None,
) -> torch.Tensor:
    """The yaw rate that turns away the heading `error`: proportional and integral, clamped to `yaw_rate`.

    Adds `error dt` to `integral` in place where `integrate` (default everywhere), held where the integral term alone
    would reach the yaw-rate limit (no windup).
    """
    low, high = yaw_rate
    if ki > 0.0:
        step = error * dt if integrate is None else torch.where(integrate, error * dt, 0.0)
        limit = max(abs(low), abs(high)) / ki
        integral.add_(step).clamp_(-limit, limit)
    return (kp * error + ki * integral).clamp(low, high)


@configclass
class StripVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = StripVelocityCommand
    speeds: list[float] = [0.5]  # [m/s] commanded per env, cycled over the envs
    # [m] steer at the centreline this far ahead; 0 holds the heading at 0
    lookahead: float = 1.0
    # [1/s^2] on the heading error, next to `heading_control_stiffness`; 0: proportional only
    heading_integral_gain: float = 0.5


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
    # for the robot's config to retarget; `Walk` drops it
    base_contact = TerminationsCfg().base_contact


@configclass
class WalkEventsCfg(EventsCfg):
    reset_sand_history = EventTerm(func=reset_sand_history, mode="reset")
    # every env step; the env sets its params
    grounds = EventTerm(
        func=GroundsTerm,  # ty: ignore[invalid-argument-type]  # a class term, typed as a function
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"grounds": []},
    )


@configclass
class Walk(_VelocityEnvCfg):
    """Mixed into a velocity task's env config: its policy (observations and actuators), on Newton.

    The robot walks straight ahead at `commands.base_velocity.speeds` over grounds that the env builds.
    """

    events: WalkEventsCfg = WalkEventsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        physics = self.sim.physics
        assert isinstance(physics, RoughPhysicsCfg)
        physics.default = physics.newton_mjwarp  # the rough preset's MuJoCo-Warp settings
        scene = self.scene
        # the env's boxes are the ground; the task's sensors are unused and couplers reject contact sensors
        scene.terrain = None
        for name, value in list(vars(scene).items()):
            if isinstance(value, SensorBaseCfg):
                setattr(scene, name, None)
        # so the collision margin reaches every collider
        scene.robot.spawn.make_uninstanceable = True

        command = self.commands.base_velocity
        # NOTE: the strips and the course steer back to the centreline (pure pursuit + integral), so a policy's own
        # turning or sideways drift doesn't decide the crossing; `veered` then means failing to follow the path.
        # The drift still shows in `steady_lateral_speed_mps` and `steady_yaw_rate_radps`. For Isaac Lab's
        # open-loop heading command: lookahead=0, heading_integral_gain=0, heading_control_stiffness=0.5.
        self.commands.base_velocity = StripVelocityCommandCfg(
            asset_name=command.asset_name,
            resampling_time_range=(1.0e6, 1.0e6),
            rel_standing_envs=0.0,
            rel_heading_envs=1.0,
            heading_command=True,
            ranges=command.ranges,
        )
        # only the policy observation, RMA's history of it and the perceptive policies' height map are needed; the
        # other groups read the contact sensor
        for name, group in list(vars(self.observations).items()):
            if isinstance(group, ObservationGroupCfg) and name != "policy":
                setattr(self.observations, name, None)
        add_history(self.observations)
        # the benchmark robots name the height map's body; other tasks put on the strip (`strip_task`) do not
        body = getattr(self, "perception_body", None)
        if body is not None:
            add_perception(self, body)
        events = self.events
        # Isaac Lab's fixed friction: no randomization in evaluation, and `robot_friction` is PhysX-only
        events.physics_material = EventsCfg().physics_material
        events.add_base_mass = events.base_com = None
        events.base_external_force_torque = events.push_robot = None
        events.reset_base.params["pose_range"] = {"y": (-0.05, 0.05), "yaw": (-0.05, 0.05)}
        events.reset_base.params["velocity_range"] = {}
        for name in list(vars(self.rewards)):
            setattr(self.rewards, name, None)
        self.terminations.base_contact = None
        self.curriculum.terrain_levels = None

    def play_mode(self) -> None:
        # the velocity task's also edits the terrain, which the env builds instead; pushes are already off
        ManagerBasedRLEnvCfg.play_mode(self)

    def walk(self, spawn_x: float, length: float, margin: float) -> None:
        """Spawn the robot at `spawn_x` on `length` [m] of ground; it collides with the grounds' contact `margin`."""
        from oamt.sand.mpm import collision_props  # noqa: PLC0415

        self.scene.env_spacing = length + 1.0
        robot = self.scene.robot
        robot.init_state.pos = (spawn_x, 0.0, robot.init_state.pos[2])
        robot.spawn.collision_props = collision_props(margin)


@configclass
class Strip(Walk):
    strip: StripCfg = StripCfg()
    terminations: StripTerminationsCfg = StripTerminationsCfg()


@configclass
class StripEnvCfg(Strip, BenchFlatEnvCfg):
    """The flat benchmark task on the strip."""


@configclass
class G1StripEnvCfg(Strip, g1.G1BenchRoughEnvCfg):
    """The G1's benchmark task on the strip."""


STRIP_CFGS: dict[str, type[Strip]] = {"AnymalD": StripEnvCfg, "G1": G1StripEnvCfg}


def material_env_cfg(ground: str, long: bool = False, robot: str = "AnymalD") -> Strip:
    """`robot`'s material-suite strip with `ground` in its pit; `long`: the long pit at 1 m/s.

    Gravel runs on PhysX, where its stones hold.
    """
    cfg = STRIP_CFGS[robot]()
    depth, ramp = PITS[ground]
    if long:
        cast(StripVelocityCommandCfg, cfg.commands.base_velocity).speeds = [1.0]
    for field, value in {
        **(LONG_STRIP if long else MATERIAL_STRIP),
        "ground": ground,
        "pit_depth": depth,
        "ramp_length": ramp,
    }.items():
        setattr(cfg.strip, field, value)
    if ground == "gravel":
        use_physx(cfg)
    return cfg


def use_physx(cfg: Walk) -> None:
    """Gravel's stones hold on PhysX only."""
    physics = cfg.sim.physics
    assert isinstance(physics, RoughPhysicsCfg)
    physics.default = physics.ovphysx


def strip_task(task: str) -> str:
    """`task` if it is a strip task, else `<task>-Strip`, registered with `task`'s env config on the strip."""
    spec = gym.spec(task)
    if spec.entry_point == STRIP_ENV:
        return task
    entry = spec.kwargs["env_cfg_entry_point"]
    if not isinstance(entry, str):
        raise ValueError(f"{task} is not a velocity task to put on the strip")
    module, name = entry.split(":")
    base = getattr(importlib.import_module(module), name)
    if f"{task}-Strip" not in gym.registry:
        gym.register(
            id=f"{task}-Strip",
            entry_point=STRIP_ENV,
            disable_env_checker=True,
            kwargs={
                **spec.kwargs,
                "env_cfg_entry_point": configclass(type(f"Strip{name}", (Strip, base), {})),
            },
        )
    return f"{task}-Strip"
