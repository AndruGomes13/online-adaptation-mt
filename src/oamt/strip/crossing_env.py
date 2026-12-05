"""The strip task's env: builds the strip from `StripEnvCfg.strip` and tracks one crossing per episode."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, get_args

import isaaclab.sim as sim_utils
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_newton.sim.schemas import NewtonCollisionCfg

from oamt.sand.mpm import reset_sand_solver, sand_diverged
from oamt.strip.env import StripEnvCfg, StripVelocityCommand
from oamt.strip.metrics import CrossingTracker, Outcome, episode_log
from oamt.strip.scene import SANDS, Ground, add_strip, strip_sand_cfg

if TYPE_CHECKING:
    from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData

ROBOT_PRIMS = r"/World/envs/env_.*/Robot"


class StripEnv(ManagerBasedRLEnv):
    """Each episode is one crossing at the env's commanded speed.

    A step's finished crossings come out as `extras["crossings"]` (one record per crossing, with its env index) and
    as their outcome rates and metric means in `extras["log"]["Crossing/..."]`.
    """

    cfg: StripEnvCfg

    def __init__(self, cfg: StripEnvCfg, render_mode: str | None = None, **kwargs: object) -> None:
        strip = cfg.strip
        if strip.ground not in get_args(Ground):
            raise ValueError(
                f"unknown ground {strip.ground!r}; one of {', '.join(get_args(Ground))}"
            )
        if strip.ground in SANDS and cfg.scene.num_envs > 1:
            # the solver history resets for every env at once, under the others still in the sand
            raise ValueError(f"the {strip.ground} ground runs one env, not {cfg.scene.num_envs}")
        layout = strip.layout()
        sand = strip_sand_cfg(layout, strip.ground)
        cfg.scene.env_spacing = layout.total_length + 1.0
        cfg.episode_length_s = strip.max_time + 5.0  # the crossing ends first (stuck at max_time)
        robot = cfg.scene.robot
        robot.init_state.pos = (layout.spawn_x, 0.0, robot.init_state.pos[2])
        robot.spawn.collision_props = [
            sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            NewtonCollisionCfg(contact_margin=sand.particle_spacing, contact_gap=0.0),
        ]
        add_strip(cfg.scene, cfg.sim, layout, sand, strip.ground, [ROBOT_PRIMS])
        self.tracker = CrossingTracker(
            layout,
            cfg.scene.num_envs,
            cfg.sim.dt * cfg.decimation,
            mass=0.0,  # set once the robot exists
            device=cfg.sim.device,
            sunken=strip.ground != "flat",
        )
        self._tracked_step = -1
        self._sand = None
        self._ready = False  # the base class may reset while it builds the env
        super().__init__(cfg, render_mode, **kwargs)
        robot = self.scene["robot"]
        self._feet, _ = robot.find_bodies(".*FOOT")
        self._sand = self.scene.deformable_objects.get("sand")
        self.tracker.mass = float(robot.data.body_mass.torch[0].sum())
        self._ready = True
        self._start(torch.arange(self.num_envs, device=self.device))

    @property
    def command(self) -> StripVelocityCommand:
        return cast(StripVelocityCommand, self.command_manager.get_term("base_velocity"))

    def track(self) -> None:
        """Advance every crossing by this env step; once per step, whichever termination term asks first."""
        if self._tracked_step == self.common_step_counter:
            return
        self._tracked_step = self.common_step_counter
        self.extras["crossings"] = []  # filled by this step's resets
        data, origins = self.scene["robot"].data, self.scene.env_origins
        diverged = None
        if self._sand is not None:
            particles = cast("MPMObjectData", self._sand.data)
            diverged = sand_diverged(particles.particle_pos_w.torch, particles.particle_vel_w.torch)
        self.tracker.update(
            self.episode_length_buf * self.step_dt,
            data.root_pos_w.torch - origins,
            data.root_lin_vel_b.torch,
            data.projected_gravity_b.torch,
            data.body_pos_w.torch[:, self._feet] - origins[:, None],
            (data.applied_torque.torch * data.joint_vel.torch).abs().sum(dim=1),
            diverged,
        )

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        finished = []
        if self._ready:
            done = ids[self.tracker.outcome[ids] != Outcome.NONE]
            records = self.tracker.records(done)
            finished = [{"env": i, **r} for i, r in zip(done.tolist(), records, strict=True)]
        super()._reset_idx(env_ids)  # starts a fresh episode log
        if finished:
            self.extras.setdefault("crossings", []).extend(finished)
            self.extras["log"].update(episode_log(finished))
        if self._sand is not None:
            # the asset reset restores the particles but not the solver history (see `reset_sand_solver`)
            reset_sand_solver()
        if self._ready:
            self._start(ids)

    def _start(self, env_ids: torch.Tensor) -> None:
        layout, speeds = self.tracker.layout, self.command.speeds[env_ids]
        walk = 3.0 * (layout.finish_x - layout.spawn_x) / speeds
        self.tracker.start(env_ids, speeds, walk.clamp(max=self.cfg.strip.max_time))
