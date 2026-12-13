"""The arena paths task's env: the arena, and one tracked run along a path per episode."""

from __future__ import annotations

from typing import cast

import torch

from oamt.arena.arena_env import ArenaEnv
from oamt.arena.env import fell, left
from oamt.arena.path_task import ArenaPathCommand, ArenaPathCommandCfg, ArenaPaths
from oamt.arena.paths import PATHS, Outcome, PathSet, PathTracker, episode_log
from oamt.course.env import diverged

EPISODE_SLACK = 5.0  # [s] past the longest run's timeout, so that the run ends its episode


class PathEnv(ArenaEnv):
    """Each episode is one run along the env's path.

    A step's finished runs come out as `extras["episodes"]` (one record per run, with its env index) and as their
    outcome rates and metric means in `extras["log"]["Path/..."]`.
    """

    cfg: ArenaPaths
    episode_log = staticmethod(episode_log)

    def __init__(self, cfg: ArenaPaths, render_mode: str | None = None, **kwargs: object) -> None:
        command = cast(ArenaPathCommandCfg, cfg.commands.base_velocity)
        paths = PathSet([PATHS[name] for name in command.paths])
        reach = cfg.arena.size / 2 - cfg.arena.margin
        if paths.extent() > reach:
            raise ValueError(
                f"a path reaches {paths.extent():.2f} m from the centre; at most {reach} m"
            )
        longest = paths.length.max().item() / min(command.speeds)
        cfg.arena.max_time = command.timeout_factor * longest + EPISODE_SLACK
        self.tracker = PathTracker(
            paths, cfg.scene.num_envs, cfg.sim.dt * cfg.decimation, mass=0.0, device=cfg.sim.device
        )
        self._tracked_step = -1
        super().__init__(cfg, render_mode, **kwargs)
        robot = self.scene["robot"]
        self.tracker.paths = self.command.paths  # on the sim device
        self.tracker.mass = float(robot.data.body_mass.torch[0].sum())
        self._start(torch.arange(self.num_envs, device=self.device))

    @property
    def command(self) -> ArenaPathCommand:
        return cast(ArenaPathCommand, self.command_manager.get_term("base_velocity"))

    def track(self) -> None:
        """Advance every run by this env step; once per step, whichever termination term asks first."""
        if self._tracked_step == self.common_step_counter:
            return
        self._tracked_step = self.common_step_counter
        self.extras["episodes"] = []  # filled by this step's resets
        command, data = self.command, self.scene["robot"].data
        pos, _ = command.locate()
        issued = command.vel_command_b  # what the policy acted on
        self.tracker.update(
            self.episode_length_buf * self.step_dt,
            command.index,
            pos,
            arrived=command.cfg.arrived,
            fell=fell(self),
            left=left(self),
            diverged=diverged(self),
            lin_vel_error=(issued[:, :2] - data.root_lin_vel_b.torch[:, :2]).norm(dim=1),
            yaw_rate_error=data.root_ang_vel_b.torch[:, 2] - issued[:, 2],
            power=(data.applied_torque.torch * data.joint_vel.torch).abs().sum(dim=1),
        )

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        done = ids[self.tracker.outcome[ids] != Outcome.NONE]
        finished = [
            {"env": i, **r} for i, r in zip(done.tolist(), self.tracker.records(done), strict=True)
        ]
        # starts a fresh episode log; the command's reset restarts the path
        super()._reset_idx(env_ids)
        if finished:
            self.extras.setdefault("episodes", []).extend(finished)
            self.extras["log"].update(episode_log(finished))
        self._start(ids)

    def _start(self, env_ids: torch.Tensor) -> None:
        command, tracker = self.command, self.tracker
        path, speed = command.path[env_ids], command.speed[env_ids]
        nominal = tracker.paths.length[path] / speed
        tracker.start(env_ids, path, speed, command.cfg.timeout_factor * nominal)
