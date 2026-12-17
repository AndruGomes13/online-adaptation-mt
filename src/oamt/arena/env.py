"""The arena task config: a square of one ground in a rigid frame, the robot walking toward random points in it."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.envs import mdp
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg, SceneEntityCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass, replace
from isaaclab.utils.math import wrap_to_pi
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg, TerminationsCfg

from oamt.course.env import diverged
from oamt.grounds.patch import Patch
from oamt.strip.env import Walk, use_physx
from oamt.strip.layout import PITS, Box
from oamt.strip.metrics import FALL_GRAVITY_Z
from oamt.strip.scene import GROUNDS
from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.anymal_d.bench import BenchFlatEnvCfg
from oamt.tasks.g1 import bench as g1

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

PUSH_INTERVAL = 2.0  # [s]
ARENA_FALL_HEIGHT = 0.2  # [m] of base above the floor


@configclass
class ArenaCfg:
    ground: str = "snow"
    size: float = 6.0  # [m] side of the square
    border: float = 1.0  # [m] of rigid frame around it
    margin: float = 1.0  # [m] targets keep this far from the edge; below 0, they lie on the frame
    reach: float = 0.0  # [m] past the edge, onto the frame, a robot may walk before it has left
    arrived: float = 0.3  # [m]
    speed: tuple[float, float] = (0.3, 1.0)  # [m/s]
    direction: tuple[float, float] = (-math.pi, math.pi)  # [rad] of walking in the base frame
    straight: bool = (
        False  # walk straight at the target while turning `direction` toward it (`steer`)
    )
    yaw: tuple[float, float] = (-math.pi, math.pi)  # [rad] the robot spawns facing
    max_time: float = 20.0  # [s]
    # of the ice, making it a rigid slab of any friction; None: the ground's own
    friction: float | None = None
    # [m/s] largest velocity step in x and in y, every `PUSH_INTERVAL`; the training's is 0.5
    push: float = 0.0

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
    straight: bool = False,
) -> torch.Tensor:
    """(vx, vy, yaw rate) in the base frame: walk along `direction` and turn it toward `target`.

    The speed drops to zero while the walking direction points away from the target, so a robot standing still the
    wrong way tracks it. With `straight` the robot walks at the target at full speed, whichever way it faces.
    """
    to_target = target - pos
    error = wrap_to_pi(torch.atan2(to_target[:, 1], to_target[:, 0]) - heading - direction)
    if straight:
        v, along = speed, direction + error
    else:
        v, along = speed * torch.cos(error).clamp(min=0.0), direction
    return torch.stack(
        (v * torch.cos(along), v * torch.sin(along), (gain * error).clamp(*yaw_rate)), dim=1
    )


class ArenaVelocityCommand(UniformVelocityCommand):
    """Each env walks to a random target in the arena; a new target on arrival or after the resampling time."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        self.arena = cast(Arena, env.cfg).arena
        self.target = torch.zeros(env.num_envs, 2, device=env.device)
        self.direction = torch.zeros(env.num_envs, device=env.device)
        self.speed = torch.zeros(env.num_envs, device=env.device)
        super().__init__(cfg, env)
        self.metrics["targets_reached"] = torch.zeros(env.num_envs, device=env.device)

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        arena = self.arena
        half = arena.size / 2 - arena.margin
        self.target[env_ids] = self.target[env_ids].uniform_(-half, half)
        self.direction[env_ids] = self.direction[env_ids].uniform_(*arena.direction)
        self.speed[env_ids] = self.speed[env_ids].uniform_(*arena.speed)
        standing = torch.rand_like(self.speed[env_ids]) < self.cfg.rel_standing_envs
        self.is_standing_env[env_ids] = standing

    def _update_command(self) -> None:
        pos = base_pos(self._env)[:, :2]
        arrived = (pos - self.target).norm(dim=1) < self.arena.arrived
        self.time_left.masked_fill_(arrived, 0.0)  # resampled next step
        self.metrics["targets_reached"] += arrived
        command = steer(
            pos,
            self.robot.data.heading_w.torch,
            self.target,
            self.direction,
            self.speed,
            self.cfg.heading_control_stiffness,
            self.cfg.ranges.ang_vel_z,
            self.arena.straight,
        )
        self.vel_command_b[:] = command * ~self.is_standing_env[:, None]


def base_pos(env: ManagerBasedEnv) -> torch.Tensor:
    return env.scene["robot"].data.root_pos_w.torch - env.scene.env_origins


def fell(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Tilted past 60 degrees, or the base low over what the robot walks on."""
    arena = cast(Arena, env.cfg).arena
    floor = -arena.depth if GROUNDS[arena.ground].stands_on_floor else 0.0
    tilted = env.scene["robot"].data.projected_gravity_b.torch[:, 2] > FALL_GRAVITY_Z
    return tilted | (base_pos(env)[:, 2] - floor < ARENA_FALL_HEIGHT)


def ended(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """The termination label: the base's contact (`external_contact`), or the arena's own fall or divergence."""
    contact = oamt_mdp.external_contact(env, threshold, sensor_cfg)
    return contact | (fell(env) | diverged(env))[:, None]


def left(env: ManagerBasedRLEnv) -> torch.Tensor:
    arena = cast(Arena, env.cfg).arena
    return (base_pos(env)[:, :2].abs() > arena.size / 2 + arena.reach).any(dim=1)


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
        self.commands.base_velocity = UniformVelocityCommandCfg(
            class_type=ArenaVelocityCommand,
            asset_name=command.asset_name,
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.02,
            heading_control_stiffness=command.heading_control_stiffness,
            ranges=replace(command.ranges, heading=None),
        )


@configclass
class ArenaEnvCfg(Arena, BenchFlatEnvCfg):
    """The flat benchmark task in the arena."""


def push_robot(push: float) -> EventTerm:
    """A random step of up to `push` [m/s] in the base's world x and y velocity, every `PUSH_INTERVAL`."""
    return EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(PUSH_INTERVAL, PUSH_INTERVAL),
        params={"velocity_range": {"x": (-push, push), "y": (-push, push)}},
    )


@configclass
class ArenaWorldModelEnvCfg(ArenaEnvCfg):
    """The arena as a place to learn: what `Walk` drops for evaluation, back as the benchmark trains with it.

    Contacts count only the ground (`external_contact`): Newton's contact margin presses the base and the thighs
    together while the robot walks upright. Every termination but a time-out sets the termination label and costs
    `termination_penalty`, so that real and imagined rollouts both pay for a fall.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        bench = BenchFlatEnvCfg()
        self.scene.contact_forces = bench.scene.contact_forces
        self.scene.contact_forces.filter_prim_paths_expr = list(oamt_mdp.ROBOT_PARTNERS)
        self.rewards = bench.rewards
        self.rewards.undesired_contacts.func = oamt_mdp.undesired_contacts
        self.terminations.base_contact = bench.terminations.base_contact
        self.terminations.base_contact.func = oamt_mdp.external_illegal_contact
        observations = self.observations
        observations.state = bench.observations.state
        observations.goal = bench.observations.goal
        observations.labels = bench.observations.labels
        for term in vars(observations.labels).values():
            if isinstance(term, ObservationTermCfg):
                term.func = oamt_mdp.external_contact
        observations.labels.base_contact.func = ended
        self.arena.straight = True
        # the bench's rewards as its __post_init__ left them, but for turning, which the arena's steering needs, and
        # joint accelerations, which on ice outweigh the tracking terms and teach the policy to stand still
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.dof_acc_l2.weight = -2.5e-8
        self.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-2000.0)  # ty: ignore[missing-attribute]
        # the world model learns from the observations before a reset (MBPOPPO.process_env_step)
        self.compute_final_obs = True
        # 4096 robots on mud or snow need up to 13 million; Newton drops the contacts beyond the limit
        physics = self.sim.physics
        assert isinstance(physics, RoughPhysicsCfg)
        physics.newton_mjwarp.collision_cfg.max_triangle_pairs = 20_000_000


@configclass
class ArenaTrainEnvCfg(ArenaWorldModelEnvCfg):
    """Training on the arena's ground with the benchmark's commands and, but for falls and accelerations, its rewards.

    From scratch, a policy needs every pair of velocity and yaw rate, not only those that steer to a target.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.base_velocity = BenchFlatEnvCfg().commands.base_velocity
        self.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)  # ty: ignore[missing-attribute]
        # on soft ground the joint accelerations at full weight outweigh tracking
        self.rewards.dof_acc_l2.weight = -2.5e-8


@configclass
class G1ArenaEnvCfg(Arena, g1.G1BenchRoughEnvCfg):
    """The G1's benchmark task in the arena; it walks forward only."""

    arena: ArenaCfg = ArenaCfg(direction=(0.0, 0.0))


def arena_env_cfg(ground: str, robot: str = "AnymalD", world_model: bool = False) -> Arena:
    """The arena of `ground` for `robot`; with `world_model`, the ANYmal-D's learning variant."""
    if world_model and robot != "AnymalD":
        raise ValueError("the arena's world-model variant exists for the ANYmal-D only")
    if world_model and ground == "gravel":
        # PhysX takes one partner per filter expression and `ROBOT_PARTNERS` is one for all of the robot's bodies
        raise ValueError("the arena's world-model variant needs Newton; gravel runs on PhysX")
    if world_model:
        cfg = ArenaWorldModelEnvCfg()
    else:
        cfg = {"AnymalD": ArenaEnvCfg, "G1": G1ArenaEnvCfg}[robot]()
    cfg.arena.ground = ground
    if world_model and not GROUNDS[ground].stands_on_floor:
        # targets on the rigid frame too, so that learning keeps stepping between it and the ground
        cfg.arena.margin, cfg.arena.reach = -cfg.arena.border / 2, cfg.arena.border
    if ground == "gravel":
        use_physx(cfg)
        cfg.scene.num_envs = 8  # ~3.5k stones each
    return cfg


def arena_train_env_cfg(ground: str) -> ArenaTrainEnvCfg:
    cfg = ArenaTrainEnvCfg()
    cfg.arena.ground = ground
    cfg.scene.num_envs = 4096
    return cfg
