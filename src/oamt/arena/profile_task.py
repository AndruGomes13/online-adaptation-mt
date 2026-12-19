"""The arena tracking task config: open-loop command profiles from the arena's centre, one per episode.

Every env runs one profile of `ArenaProfileCommandCfg.profiles`, cycled over the envs. `oamt.arena.profiles` has the
profiles and the metrics; `ProfileEnv` builds the arena and tracks each run, whose outcome ends the episode
(`ProfileTerminationsCfg`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace
from isaaclab_tasks.core.velocity.velocity_env_cfg import TerminationsCfg

from oamt.arena.env import Arena
from oamt.arena.profiles import PROFILES, Outcome, ProfileSet
from oamt.grounds.soil import foot_of
from oamt.strip.env import use_physx
from oamt.tasks.anymal_d.bench import BenchFlatEnvCfg
from oamt.tasks.g1 import bench as g1

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

    from oamt.arena.profile_env import ProfileEnv


class ArenaProfileCommand(UniformVelocityCommand):
    """Each env's profile: the command of the segment its episode is in, whatever the robot does."""

    cfg: ArenaProfileCommandCfg

    def __init__(self, cfg: ArenaProfileCommandCfg, env: ManagerBasedEnv) -> None:
        names = cfg.profiles
        self.profiles = ProfileSet([PROFILES[name] for name in names], env.device)
        self.profile = torch.arange(env.num_envs, device=env.device) % len(names)
        super().__init__(cfg, env)

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        self.vel_command_b[env_ids] = 0.0  # until the next update; a reset alone runs none

    def _update_command(self) -> None:
        env = cast("ManagerBasedRLEnv", self._env)
        t = env.episode_length_buf * env.step_dt
        segment = self.profiles.segment(self.profile, t)
        self.vel_command_b[:] = self.profiles.command[self.profile, segment]


@configclass
class ArenaProfileCommandCfg(UniformVelocityCommandCfg):
    class_type: type = ArenaProfileCommand
    profiles: list[str] = list(PROFILES)


def profile_outcome(env: ProfileEnv, outcome: str) -> torch.Tensor:
    """Whether each env's profile just ended with `outcome` (tracks it once per step)."""
    env.track()
    return env.tracker.outcome == Outcome[outcome.upper()]


@configclass
class ProfileTerminationsCfg:
    """The outcome of a profile ends its episode; finishing it and leaving the arena are not falls."""

    done = DoneTerm(func=profile_outcome, params={"outcome": "done"}, time_out=True)
    fell = DoneTerm(func=profile_outcome, params={"outcome": "fell"})
    left = DoneTerm(func=profile_outcome, params={"outcome": "left"}, time_out=True)
    diverged = DoneTerm(func=profile_outcome, params={"outcome": "diverged"})
    # for the robot's config to retarget; `Walk` drops it
    base_contact = TerminationsCfg().base_contact


@configclass
class ArenaProfiles(Arena):
    terminations: ProfileTerminationsCfg = ProfileTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        command = self.commands.base_velocity
        self.commands.base_velocity = ArenaProfileCommandCfg(
            asset_name=command.asset_name,
            resampling_time_range=(1.0e6, 1.0e6),
            rel_standing_envs=0.0,
            ranges=replace(command.ranges, heading=None),
        )


@configclass
class ArenaProfilesEnvCfg(ArenaProfiles, BenchFlatEnvCfg):
    """The flat benchmark task tracking the arena's command profiles."""


@configclass
class G1ArenaProfilesEnvCfg(ArenaProfiles, g1.G1BenchRoughEnvCfg):
    """The G1's benchmark task tracking the arena's command profiles."""


def profiles_env_cfg(ground: str, robot: str = "AnymalD") -> ArenaProfiles:
    """`robot` tracking the profiles on `ground`: 6 runs of each, on gravel 2.

    The G1 walks forward only, so it tracks the profiles without backward or sideways walking. Overriding the
    profiles later keeps this number of envs: set `scene.num_envs` to match.
    """
    cfg = {"AnymalD": ArenaProfilesEnvCfg, "G1": G1ArenaProfilesEnvCfg}[robot]()
    cfg.arena.ground = ground
    # `Walk` drops the contact sensors; one on the feet measures their slip (`oamt.effort.FootSlip`)
    feet = f"{{ENV_REGEX_NS}}/Robot/{foot_of(cfg).bodies}"
    cfg.scene.contact_forces = ContactSensorCfg(prim_path=feet)
    command = cast(ArenaProfileCommandCfg, cfg.commands.base_velocity)
    if robot == "G1":
        command.profiles = [name for name in PROFILES if name not in ("backward", "sideways")]
    runs = 6
    if ground == "gravel":
        use_physx(cfg)
        runs = 2  # ~3.5k stones each
    cfg.scene.num_envs = runs * len(command.profiles)
    return cfg
