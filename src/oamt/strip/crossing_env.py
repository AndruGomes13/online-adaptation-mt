"""The strip task's env: builds the strip from `Strip.strip` and tracks one crossing per episode."""

from __future__ import annotations

from typing import cast

import torch
from isaaclab.envs import ManagerBasedRLEnv

from oamt.effort import joint_power
from oamt.grounds.base import immovable_apart, newton_hooks, on_newton
from oamt.grounds.soil import foot_of
from oamt.sand.mdp import sand_blew_up
from oamt.strip.env import Strip, StripVelocityCommand
from oamt.strip.metrics import CrossingTracker, Outcome, episode_log
from oamt.strip.scene import add_strip, ground_cfg, pit_z


class StripEnv(ManagerBasedRLEnv):
    """Each episode is one crossing at the env's commanded speed.

    A step's finished crossings come out as `extras["episodes"]` (one record per crossing, with its env index) and
    as their outcome rates and metric means in `extras["log"]["Crossing/..."]`.
    """

    cfg: Strip
    episode_log = staticmethod(episode_log)

    def __init__(self, cfg: Strip, render_mode: str | None = None, **kwargs: object) -> None:
        strip, newton = cfg.strip, on_newton(cfg)
        ground, layout = ground_cfg(strip.ground, newton), strip.layout()
        cfg.walk(layout.spawn_x, layout.total_length, ground.contact_margin)
        cfg.episode_length_s = strip.max_time + 5.0  # the crossing ends first (stuck at max_time)
        add_strip(cfg, layout, strip.ground)
        cfg.events.grounds.params = {"grounds": [(ground, layout.pit)]}
        self.tracker = CrossingTracker(
            layout,
            cfg.scene.num_envs,
            cfg.sim.dt * cfg.decimation,
            mass=0.0,  # set once the robot exists
            device=cfg.sim.device,
            pit_z=pit_z(strip.ground, layout),
            pit_edge=getattr(ground, "edge", 0.0),  # the piles'
        )
        self._tracked_step = -1
        with newton_hooks(*[ground.world_hook(layout.pit), immovable_apart] if newton else []):
            super().__init__(cfg, render_mode, **kwargs)  # resets nothing
        robot = self.scene["robot"]
        self._feet, _ = robot.find_bodies(foot_of(cfg).bodies)
        self.tracker.mass = float(robot.data.body_mass.torch[0].sum())
        self._start(torch.arange(self.num_envs, device=self.device))

    @property
    def command(self) -> StripVelocityCommand:
        return cast(StripVelocityCommand, self.command_manager.get_term("base_velocity"))

    def track(self) -> None:
        """Advance every crossing by this env step; once per step, whichever termination term asks first."""
        if self._tracked_step == self.common_step_counter:
            return
        self._tracked_step = self.common_step_counter
        self.extras["episodes"] = []  # filled by this step's resets
        data, origins = self.scene["robot"].data, self.scene.env_origins
        self.tracker.update(
            self.episode_length_buf * self.step_dt,
            data.root_pos_w.torch - origins,
            data.root_lin_vel_b.torch,
            data.root_ang_vel_b.torch,
            data.projected_gravity_b.torch,
            data.body_pos_w.torch[:, self._feet] - origins[:, None],
            joint_power(self.scene["robot"]),
            sand_blew_up(self),
        )

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        done = ids[self.tracker.outcome[ids] != Outcome.NONE]
        finished = [
            {"env": i, **r} for i, r in zip(done.tolist(), self.tracker.records(done), strict=True)
        ]
        super()._reset_idx(env_ids)  # starts a fresh episode log; the reset events reset the sand
        if finished:
            self.extras.setdefault("episodes", []).extend(finished)
            self.extras["log"].update(episode_log(finished))
        self._start(ids)

    def _start(self, env_ids: torch.Tensor) -> None:
        layout, speeds = self.tracker.layout, self.command.speeds[env_ids]
        walk = 3.0 * (layout.finish_x - layout.spawn_x) / speeds
        self.tracker.start(env_ids, speeds, walk.clamp(max=self.cfg.strip.max_time))
