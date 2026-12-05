"""The course task's env: builds the course of `CourseEnvCfg.course` and runs its grounds."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv

from oamt.course.env import CourseEnvCfg
from oamt.grounds.base import immovable_apart, newton_hooks, on_newton
from oamt.sand.mpm import kinematic_box_cfg
from oamt.strip.layout import PITS
from oamt.strip.scene import ground_cfg


class CourseEnv(ManagerBasedRLEnv):
    cfg: CourseEnvCfg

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
        with newton_hooks(*hooks):
            super().__init__(cfg, render_mode, **kwargs)
