"""The course: an approach runway, each ground in its own dug pit with solid ground between them, an exit runway.

Each pit is a strip pit (`StripLayout` boxes, ramps where the ground wants them) shifted along x; its ground fills
a `Patch` named after it. An episode ends when the robot walks past the course, falls (as on the strip), its state
blows up, or it runs out of time.
`oamt.course.course_env.CourseEnv` builds it and reports each episode (`episode_log`).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from isaaclab.envs import mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.velocity_env_cfg import TerminationsCfg

from oamt.grounds.patch import Patch
from oamt.strip.env import Walk
from oamt.strip.layout import PITS, Box, StripLayout
from oamt.strip.metrics import FALL_GRAVITY_Z, FALL_HEIGHT, floor_z
from oamt.strip.scene import GROUNDS
from oamt.tasks.anymal_d.bench import BenchFlatEnvCfg
from oamt.tasks.g1 import bench as g1

if TYPE_CHECKING:  # importing the env classes loads USD, which must wait for Kit on Isaac Sim
    from isaaclab.envs import ManagerBasedRLEnv


@configclass
class CourseCfg:
    """Dimensions [m]; pit i starts at x = i * (pit_length + gap)."""

    grounds: list[str] = ["foam", "memory_foam", "ice", "water", "snow", "mud"]
    pit_length: float = 2.0
    pit_width: float = 2.0
    gap: float = 1.0  # solid ground between two pits
    approach_length: float = 2.5
    exit_length: float = 1.5
    spawn_gap: float = 1.5  # spawn point (base) to the start of the first pit
    finish_margin: float = 0.5  # done once the base is this far past the end of the last pit
    # [s] episode length; the default course is 19 m from the spawn, 38 s at 0.5 m/s
    max_time: float = 60.0

    @property
    def length(self) -> float:
        """From the start of the first pit to the end of the last."""
        n = len(self.grounds)
        return n * self.pit_length + (n - 1) * self.gap

    @property
    def total_length(self) -> float:
        return self.approach_length + self.length + self.exit_length

    def pit_x(self, i: int) -> float:
        return i * (self.pit_length + self.gap)

    def pit(self, i: int) -> StripLayout:
        """Pit i as a strip of its own, at x = 0."""
        depth, ramp = PITS[self.grounds[i]]
        return StripLayout(self.pit_length, self.pit_width, depth, ramp_length=ramp)

    def patch(self, i: int) -> Patch:
        """The patch ground i fills, in the env frame."""
        x0, pit = self.pit_x(i), self.pit(i).pit
        floor = pit.floor_z
        shifted = None if floor is None else (lambda x, y: floor(np.asarray(x) - x0, y))
        return dataclasses.replace(pit, x=x0, floor_z=shifted, name=self.grounds[i])

    def boxes(self) -> list[Box]:
        """Every rigid box: the runways, the gaps, and each pit's floor, side walls and ramps."""
        last = len(self.grounds) - 1
        pits = [self.pit(i) for i in range(last + 1)]
        half = self.pit_width / 2 + pits[0].wall_width
        bottom = -max(p.pit_depth + p.base_thickness for p in pits)
        boxes = [
            Box.from_corners("approach", (-self.approach_length, -half, bottom), (0.0, half, 0.0))
        ]
        for i, (ground, pit) in enumerate(zip(self.grounds, pits, strict=True)):
            x0 = self.pit_x(i)
            for box in pit.boxes(sunken=True):
                if box.name not in ("approach", "exit"):
                    center = (box.center[0] + x0, box.center[1], box.center[2])
                    boxes.append(
                        dataclasses.replace(box, name=f"{ground}_{box.name}", center=center)
                    )
            x1 = x0 + self.pit_length
            name, end = ("exit", self.exit_length) if i == last else (f"gap_{i}", self.gap)
            boxes.append(Box.from_corners(name, (x1, -half, bottom), (x1 + end, half, 0.0)))
        return boxes


def past_course(env: ManagerBasedRLEnv) -> torch.Tensor:
    course = cast(Course, env.cfg).course
    x = env.scene["robot"].data.root_pos_w.torch[:, 0] - env.scene.env_origins[:, 0]
    return x > course.length + course.finish_margin


def fell(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The strip's fall: tilted past 60 degrees, or the base low over what the robot walks on.

    That is the ground's surface or, in a pit the robot wades through, the pit's floor, ramps included.
    """
    course, robot = cast(Course, env.cfg).course, env.scene["robot"]
    pos = robot.data.root_pos_w.torch - env.scene.env_origins
    floor = torch.zeros_like(pos[:, 2])
    for i, ground in enumerate(course.grounds):
        if GROUNDS[ground].stands_on_floor:
            floor += floor_z(course.pit(i), pos[:, 0] - course.pit_x(i), pos[:, 1])
    tilted = robot.data.projected_gravity_b.torch[:, 2] > FALL_GRAVITY_Z
    return tilted | (pos[:, 2] - floor < FALL_HEIGHT)


def diverged(env: ManagerBasedRLEnv) -> torch.Tensor:
    return ~env.scene["robot"].data.root_pos_w.torch.isfinite().all(dim=-1)


# an episode's outcome: the first of its ending terms in this order
OUTCOMES = ("diverged", "fell", "done", "time_out")


def episode_log(records: list[dict[str, object]]) -> dict[str, float]:
    """Outcome shares and the mean progress and pits cleared, as `Course/<name>` entries of an env's episode log."""
    log = {f"Course/{o}": sum(r["outcome"] == o for r in records) / len(records) for o in OUTCOMES}
    for key in ("progress_m", "pits_cleared"):
        log[f"Course/{key}"] = sum(cast(float, r[key]) for r in records) / len(records)
    return log


@configclass
class CourseTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    done = DoneTerm(func=past_course, time_out=True)
    fell = DoneTerm(func=fell)
    diverged = DoneTerm(func=diverged)
    # for the robot's config to retarget; `Walk` drops it
    base_contact = TerminationsCfg().base_contact


@configclass
class Course(Walk):
    course: CourseCfg = CourseCfg()
    terminations: CourseTerminationsCfg = CourseTerminationsCfg()


@configclass
class CourseEnvCfg(Course, BenchFlatEnvCfg):
    """The flat benchmark task on the course."""


@configclass
class G1CourseEnvCfg(Course, g1.G1BenchRoughEnvCfg):
    """The G1's benchmark task on the course."""
