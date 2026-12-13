"""The arena paths task config: the robot follows fixed paths through the arena, one per episode.

Every env runs one (path, speed) pair of `ArenaPathCommandCfg.paths` x `speeds`, cycled over the envs, from the
arena's centre facing +x. `oamt.arena.paths` has the paths, the steering and the metrics; `PathEnv` builds the arena
and tracks each run, whose outcome ends the episode (`PathTerminationsCfg`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass, replace
from isaaclab_tasks.core.velocity.velocity_env_cfg import TerminationsCfg

from oamt.arena.env import Arena, base_pos
from oamt.arena.paths import PATHS, Outcome, PathSet, closest, pursue
from oamt.strip.env import heading_pi, use_physx
from oamt.tasks.anymal_d.bench import BenchFlatEnvCfg
from oamt.tasks.g1 import bench as g1

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from oamt.arena.path_env import PathEnv


class ArenaPathCommand(UniformVelocityCommand):
    """Each env follows its path at its speed: pure pursuit, and the heading's PI loop (`heading_pi`)."""

    cfg: ArenaPathCommandCfg

    def __init__(self, cfg: ArenaPathCommandCfg, env: ManagerBasedEnv) -> None:
        n, device = env.num_envs, env.device
        self.paths = PathSet([PATHS[name] for name in cfg.paths], device)
        pairs = [(p, v) for p in range(len(cfg.paths)) for v in cfg.speeds]
        self.path = torch.tensor([pairs[i % len(pairs)][0] for i in range(n)], device=device)
        self.speed = torch.tensor([pairs[i % len(pairs)][1] for i in range(n)], device=device)
        self.index = torch.zeros(n, dtype=torch.long, device=device)  # the closest path point
        self.heading_integral = torch.zeros(n, device=device)
        super().__init__(cfg, env)

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        self.index[env_ids] = 0
        self.heading_integral[env_ids] = 0.0
        self.vel_command_b[env_ids] = 0.0  # until the next update; a reset alone runs none

    def locate(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Each env's base position and heading in its env frame, the path's start frame; moves `index` on."""
        pos = base_pos(self._env)[:, :2]
        self.index.copy_(closest(self.paths, self.path, self.index, pos))
        return pos, self.robot.data.heading_w.torch

    def _update_command(self) -> None:
        cfg = self.cfg
        pos, heading = self.locate()
        velocity, error = pursue(
            self.paths, self.path, self.index, pos, heading, self.speed, cfg.lookahead
        )
        self.vel_command_b[:, :2] = velocity
        self.vel_command_b[:, 2] = heading_pi(
            error,
            self.heading_integral,
            self._env.step_dt,
            cfg.heading_control_stiffness,
            cfg.heading_integral_gain,
            cfg.ranges.ang_vel_z,
            integrate=error.abs() < cfg.integral_band,
        )


@configclass
class ArenaPathCommandCfg(UniformVelocityCommandCfg):
    class_type: type = ArenaPathCommand
    paths: list[str] = list(PATHS)
    speeds: list[float] = [0.5, 1.0]  # [m/s]
    lookahead: float = 0.5  # [m]
    # [1/s] twice the strip's, to come out of a corner on the path
    heading_control_stiffness: float = 2.0
    # [1/s^2] on the heading error, as on the strip (stable for ki <= kp^2)
    heading_integral_gain: float = 0.5
    integral_band: float = 0.2  # [rad] the integral runs while the heading error is below this
    # a run is stuck after this times its nominal time (length / speed), as on the strip
    timeout_factor: float = 3.0
    arrived: float = 0.3  # [m] from the path's end


def path_outcome(env: PathEnv, outcome: str) -> torch.Tensor:
    """Whether each env's run just ended with `outcome` (tracks the run once per step)."""
    env.track()
    return env.tracker.outcome == Outcome[outcome.upper()]


@configclass
class PathTerminationsCfg:
    """The outcome of a run ends its episode; finishing, leaving the arena and running out of time are not falls."""

    done = DoneTerm(func=path_outcome, params={"outcome": "done"}, time_out=True)
    fell = DoneTerm(func=path_outcome, params={"outcome": "fell"})
    left = DoneTerm(func=path_outcome, params={"outcome": "left"}, time_out=True)
    stuck = DoneTerm(func=path_outcome, params={"outcome": "stuck"}, time_out=True)
    diverged = DoneTerm(func=path_outcome, params={"outcome": "diverged"})
    # for the robot's config to retarget; `Walk` drops it
    base_contact = TerminationsCfg().base_contact


@configclass
class ArenaPaths(Arena):
    terminations: PathTerminationsCfg = PathTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.arena.yaw = (0.0, 0.0)  # facing the paths' start
        command = self.commands.base_velocity
        self.commands.base_velocity = ArenaPathCommandCfg(
            asset_name=command.asset_name,
            resampling_time_range=(1.0e6, 1.0e6),
            rel_standing_envs=0.0,
            ranges=replace(command.ranges, heading=None),
        )
        self.scene.num_envs = 4 * self.pairs()

    def pairs(self) -> int:
        """How many (path, speed) pairs the envs cycle over."""
        command = cast(ArenaPathCommandCfg, self.commands.base_velocity)
        return len(command.paths) * len(command.speeds)


@configclass
class ArenaPathsEnvCfg(ArenaPaths, BenchFlatEnvCfg):
    """The flat benchmark task following the arena's paths."""


@configclass
class G1ArenaPathsEnvCfg(ArenaPaths, g1.G1BenchEnvCfg):
    """The G1's benchmark task following the arena's paths that face along: it walks forward only."""

    def __post_init__(self) -> None:
        super().__post_init__()
        command = cast(ArenaPathCommandCfg, self.commands.base_velocity)
        command.paths = [name for name, spec in PATHS.items() if spec.facing]
        self.scene.num_envs = 4 * self.pairs()


def paths_env_cfg(ground: str, robot: str = "AnymalD") -> ArenaPaths:
    cfg = {"AnymalD": ArenaPathsEnvCfg, "G1": G1ArenaPathsEnvCfg}[robot]()
    cfg.arena.ground = ground
    if ground == "gravel":
        use_physx(cfg)
        cfg.scene.num_envs = cfg.pairs()  # ~3.5k stones each
    return cfg
