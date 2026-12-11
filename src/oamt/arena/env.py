"""The arena task config: a square of one ground in a rigid frame, the robot walking toward random points in it.

`oamt.arena.arena_env.ArenaEnv` builds the frame and the ground. An episode ends on a timeout, a fall, or when the
base leaves the square.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.envs import mdp
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg, TerminationsCfg

from oamt.course.env import diverged
from oamt.grounds.patch import Patch
from oamt.strip.env import Walk
from oamt.strip.layout import PITS, Box
from oamt.strip.metrics import FALL_GRAVITY_Z
from oamt.strip.scene import GROUNDS
from oamt.tasks.anymal_d.bench import BenchFlatEnvCfg
from oamt.tasks.g1 import bench as g1

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

FALL_HEIGHT = 0.2  # [m] the Mixed ANYmal-D walks backward crouched down to 0.31 m


@configclass
class ArenaCfg:
    ground: str = "snow"
    size: float = 6.0  # [m] side of the square
    border: float = 1.0  # [m] of rigid frame around it
    margin: float = 1.0  # [m] targets keep this far from the edge
    arrived: float = 0.3  # [m]
    speed: tuple[float, float] = (0.3, 1.0)  # [m/s]
    direction: tuple[float, float] = (-math.pi, math.pi)  # [rad] of walking in the base frame
    max_time: float = 20.0  # [s]

    @property
    def depth(self) -> float:
        return PITS[self.ground][0]

    @property
    def patch(self) -> Patch:
        return Patch(self.size, self.size, self.depth, x=-self.size / 2, name=self.ground)

    def boxes(self) -> list[Box]:
        """The floor under the ground and the frame around it, flush with its surface."""
        h, b, d = self.size / 2, self.border, self.depth
        bottom = -d - 0.1
        return [
            Box.from_corners("floor", (-h, -h, bottom), (h, h, -d)),
            Box.from_corners("frame_x0", (-h - b, -h - b, bottom), (-h, h + b, 0.0)),
            Box.from_corners("frame_x1", (h, -h - b, bottom), (h + b, h + b, 0.0)),
            Box.from_corners("frame_y0", (-h, -h - b, bottom), (h, -h, 0.0)),
            Box.from_corners("frame_y1", (-h, h, bottom), (h, h + b, 0.0)),
        ]


def steer(
    pos: torch.Tensor,
    heading: torch.Tensor,
    target: torch.Tensor,
    direction: torch.Tensor,
    speed: torch.Tensor,
    gain: float,
    yaw_rate: tuple[float, float],
) -> torch.Tensor:
    """(vx, vy, yaw rate) in the base frame: walk along `direction` and turn it toward `target`.

    The speed drops to zero while the walking direction points away from the target.
    """
    to_target = target - pos
    error = wrap_to_pi(torch.atan2(to_target[:, 1], to_target[:, 0]) - heading - direction)
    v = speed * torch.cos(error).clamp(min=0.0)
    return torch.stack(
        (v * torch.cos(direction), v * torch.sin(direction), (gain * error).clamp(*yaw_rate)),
        dim=1,
    )


class ArenaVelocityCommand(UniformVelocityCommand):
    """Each env walks to a random target in the arena; a new target on arrival or after the resampling time."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        self.arena = cast(Arena, env.cfg).arena
        self.target = torch.zeros(env.num_envs, 2, device=env.device)
        self.direction = torch.zeros(env.num_envs, device=env.device)
        self.speed = torch.zeros(env.num_envs, device=env.device)
        super().__init__(cfg, env)

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        n = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        arena = self.arena
        half = arena.size / 2 - arena.margin
        self.target[env_ids] = torch.empty(n, 2, device=self.device).uniform_(-half, half)
        self.direction[env_ids] = torch.empty(n, device=self.device).uniform_(*arena.direction)
        self.speed[env_ids] = torch.empty(n, device=self.device).uniform_(*arena.speed)
        self.is_standing_env[env_ids] = (
            torch.rand(n, device=self.device) < self.cfg.rel_standing_envs
        )

    def _update_command(self) -> None:
        data = self.robot.data
        pos = data.root_pos_w.torch[:, :2] - self._env.scene.env_origins[:, :2]
        arrived = (pos - self.target).norm(dim=1) < self.arena.arrived
        self._resample(arrived.nonzero().flatten())
        self.vel_command_b[:] = steer(
            pos,
            data.heading_w.torch,
            self.target,
            self.direction,
            self.speed,
            self.cfg.heading_control_stiffness,
            self.cfg.ranges.ang_vel_z,
        )
        self.vel_command_b[self.is_standing_env] = 0.0


@configclass
class ArenaVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = ArenaVelocityCommand


def fell(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Tilted past 60 degrees, or the base low over what the robot walks on."""
    arena, data = cast(Arena, env.cfg).arena, env.scene["robot"].data
    floor = -arena.depth if GROUNDS[arena.ground].stands_on_floor else 0.0
    z = data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return (data.projected_gravity_b.torch[:, 2] > FALL_GRAVITY_Z) | (z - floor < FALL_HEIGHT)


def left(env: ManagerBasedRLEnv) -> torch.Tensor:
    arena = cast(Arena, env.cfg).arena
    pos = env.scene["robot"].data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return (pos.abs() > arena.size / 2).any(dim=1)


@configclass
class ArenaTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    left = DoneTerm(func=left, time_out=True)
    fell = DoneTerm(func=fell)
    diverged = DoneTerm(func=diverged)
    # for the robot's config to retarget; `Walk` drops it
    base_contact = TerminationsCfg().base_contact


@configclass
class Arena(Walk):
    arena: ArenaCfg = ArenaCfg()
    terminations: ArenaTerminationsCfg = ArenaTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 64
        command = self.commands.base_velocity
        self.commands.base_velocity = ArenaVelocityCommandCfg(
            asset_name=command.asset_name,
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.02,
            heading_command=True,
            heading_control_stiffness=command.heading_control_stiffness,
            ranges=command.ranges,
        )
        self.events.reset_base.params["pose_range"] = {"yaw": (-math.pi, math.pi)}


@configclass
class ArenaEnvCfg(Arena, BenchFlatEnvCfg):
    """The flat benchmark task in the arena."""


@configclass
class G1ArenaEnvCfg(Arena, g1.G1BenchEnvCfg):
    """The G1's benchmark task in the arena; it walks forward only."""

    arena: ArenaCfg = ArenaCfg(direction=(0.0, 0.0))


def arena_env_cfg(ground: str, robot: str = "AnymalD") -> Arena:
    cfg = {"AnymalD": ArenaEnvCfg, "G1": G1ArenaEnvCfg}[robot]()
    cfg.arena.ground = ground
    if ground == "gravel":  # its stones hold on PhysX only
        physics = cfg.sim.physics
        assert isinstance(physics, RoughPhysicsCfg)
        physics.default = physics.ovphysx
    return cfg
