"""The course task's env: builds the course of `CourseEnvCfg.course`, runs its grounds and reports each episode."""

from __future__ import annotations

import math

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn

from oamt.course.env import OUTCOMES, CourseEnvCfg, episode_log
from oamt.grounds.base import immovable_apart, newton_hooks, on_newton
from oamt.sand.mpm import kinematic_box_cfg
from oamt.strip.layout import PITS
from oamt.strip.scene import ground_cfg


class CourseEnv(ManagerBasedRLEnv):
    """Reports each finished episode in `extras["episodes"]`, their summary in `extras["log"]`.

    A record holds the outcome, time, progress past the start of the first pit and `blocked_by`, the first pit not
    cleared (None if all were).
    """

    cfg: CourseEnvCfg
    episode_log = staticmethod(episode_log)

    def __init__(self, cfg: CourseEnvCfg, render_mode: str | None = None, **kwargs: object) -> None:
        course, newton = cfg.course, on_newton(cfg)
        if not course.grounds:
            raise ValueError("the course needs at least one ground")
        if isinstance(course.grounds, str):
            raise ValueError(
                f"grounds is a list, got {course.grounds!r}: quote it, e.g. \"env.course.grounds=['foam','ice']\""
            )
        if missing := [name for name in course.grounds if name not in PITS]:
            raise ValueError(f"no course pit for {missing}; one of {', '.join(PITS)}")
        if len(set(course.grounds)) < len(course.grounds):
            raise ValueError(f"each ground once: its prims are named after it ({course.grounds})")
        if not (0.0 < course.spawn_gap <= course.approach_length and course.gap > 0.0):
            raise ValueError("the spawn must be on the approach and the gaps between pits positive")
        if not 0.0 <= course.finish_margin < course.exit_length:
            raise ValueError("the finish must be on the exit")
        grounds = [ground_cfg(name, newton) for name in course.grounds]
        margin = max(ground.contact_margin for ground in grounds)
        cfg.walk(-course.spawn_gap, course.total_length, margin)
        cfg.episode_length_s = course.max_time
        for box in course.boxes():
            prim = f"Course_{box.name}"
            box_cfg = kinematic_box_cfg(
                f"{{ENV_REGEX_NS}}/{prim}", box.size, box.center, margin, rot=box.quat_xyzw
            )
            setattr(cfg.scene, prim.lower(), box_cfg)
        pairs = [(ground, course.patch(i)) for i, ground in enumerate(grounds)]
        # after the boxes, as `GroundCfg.add` asks
        for ground, patch in pairs:
            ground.add(cfg, patch)
        cfg.events.grounds.params = {"grounds": pairs}
        hooks = (
            [*(ground.world_hook(patch) for ground, patch in pairs), immovable_apart]
            if newton
            else []
        )
        # furthest base x of each env's episode (env frame: the first pit starts at 0)
        self._max_x = torch.full((cfg.scene.num_envs,), -math.inf, device=cfg.sim.device)
        with newton_hooks(*hooks):
            super().__init__(cfg, render_mode, **kwargs)

    def _x(self) -> torch.Tensor:
        return self.scene["robot"].data.root_pos_w.torch[:, 0] - self.scene.env_origins[:, 0]

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        self.extras["episodes"] = []  # filled by this step's resets
        # in place: a tensor created under inference mode cannot be written outside it
        torch.maximum(self._max_x, self._x(), out=self._max_x)
        return super().step(action)

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ended = ids[self.episode_length_buf[ids] > 0]  # the first reset ends no episode
        course = self.cfg.course
        x = self._x()[ended]  # the state the episode ended in, not yet reset
        # a diverged base's last state is not finite
        reached = torch.where(
            x.isfinite(), torch.maximum(self._max_x[ended], x), self._max_x[ended]
        )
        progress = reached.clamp(0.0, course.length)
        ends = torch.tensor(
            [course.pit_x(i) + course.pit_length for i in range(len(course.grounds))],
            device=self.device,
        )
        cleared = (reached[:, None] >= ends).sum(dim=1).tolist()
        fired = {o: self.termination_manager.get_term(o)[ended].tolist() for o in OUTCOMES}
        # no term fired: env.reset() cut the episode; the next step drops its record
        outcome = [next((o for o in OUTCOMES if fired[o][k]), "cut") for k in range(len(ended))]
        finished = [
            {
                "env": i,
                "outcome": o,
                "time_s": t,
                "progress_m": p,
                "pits_cleared": c,
                "blocked_by": course.grounds[c] if c < len(course.grounds) else None,
            }
            for i, o, t, p, c in zip(
                ended.tolist(),
                outcome,
                (self.episode_length_buf[ended] * self.step_dt).tolist(),
                progress.tolist(),
                cleared,
                strict=True,
            )
        ]
        super()._reset_idx(env_ids)  # starts a fresh episode log
        self._max_x[ids] = -math.inf
        if finished:
            self.extras.setdefault("episodes", []).extend(finished)
            self.extras["log"].update(episode_log(finished))
