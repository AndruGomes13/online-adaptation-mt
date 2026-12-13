"""The arena tracking task's env: the arena, and one tracked command profile per episode."""

from __future__ import annotations

from typing import cast

import torch

from oamt.arena.arena_env import ArenaEnv
from oamt.arena.env import fell, left
from oamt.arena.profile_task import ArenaProfileCommand, ArenaProfileCommandCfg, ArenaProfiles
from oamt.arena.profiles import PROFILES, Outcome, ProfileTracker, episode_log, extent
from oamt.course.env import diverged

EPISODE_SLACK = 1.0  # [s] past the longest profile, so that the profile ends its episode


class ProfileEnv(ArenaEnv):
    """Each episode is one profile.

    A step's finished profiles come out as `extras["episodes"]` (one record per profile, with its env index) and as
    their outcome rates and metric means in `extras["log"]["Tracking/..."]`.
    """

    cfg: ArenaProfiles
    episode_log = staticmethod(episode_log)

    def __init__(
        self, cfg: ArenaProfiles, render_mode: str | None = None, **kwargs: object
    ) -> None:
        command = cast(ArenaProfileCommandCfg, cfg.commands.base_velocity)
        profiles = [PROFILES[name] for name in command.profiles]
        reach = cfg.arena.size / 2 - cfg.arena.margin
        for profile in profiles:
            if (
                extent(profile) > reach + 0.01
            ):  # the circles reach exactly 2 m, give or take extent's error
                raise ValueError(f"{profile.name} reaches past {reach} m from the centre")
        cfg.arena.max_time = max(p.duration for p in profiles) + EPISODE_SLACK
        super().__init__(cfg, render_mode, **kwargs)  # resets nothing
        self.tracker = ProfileTracker(
            self.command.profiles, self.num_envs, self.step_dt, self.device
        )
        self._tracked_step = -1
        self._start(torch.arange(self.num_envs, device=self.device))

    @property
    def command(self) -> ArenaProfileCommand:
        return cast(ArenaProfileCommand, self.command_manager.get_term("base_velocity"))

    def track(self) -> None:
        """Advance every profile by this env step; once per step, whichever termination term asks first."""
        if self._tracked_step == self.common_step_counter:
            return
        self._tracked_step = self.common_step_counter
        self.extras["episodes"] = []  # filled by this step's resets
        data = self.scene["robot"].data
        velocity = torch.cat(
            (data.root_lin_vel_b.torch[:, :2], data.root_ang_vel_b.torch[:, 2:]), dim=1
        )
        self.tracker.update(
            self.episode_length_buf * self.step_dt,
            velocity,
            fell=fell(self),
            left=left(self),
            diverged=diverged(self),
        )

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        done = ids[self.tracker.outcome[ids] != Outcome.NONE]
        finished = [
            {"env": i, **r} for i, r in zip(done.tolist(), self.tracker.records(done), strict=True)
        ]
        super()._reset_idx(env_ids)  # starts a fresh episode log
        if finished:
            self.extras.setdefault("episodes", []).extend(finished)
            self.extras["log"].update(episode_log(finished))
        self._start(ids)

    def _start(self, env_ids: torch.Tensor) -> None:
        self.tracker.start(env_ids, self.command.profile[env_ids])
