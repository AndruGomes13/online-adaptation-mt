"""Gym registrations. Importing this module registers every task."""

import importlib
from collections.abc import Callable

import gymnasium as gym

from oamt.strip.layout import PITS

_RWM = "oamt.tasks.anymal_d.rwm"
_G1 = "oamt.tasks.g1.rwm"
_BENCH = "oamt.tasks.anymal_d.bench"
_G1_BENCH = "oamt.tasks.g1.bench"

gym.register(
    id="Oamt-Velocity-Flat-AnymalD",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_RWM}:AnymalDFlatEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg:AnymalDFlatPPORunnerCfg",
    },
)

gym.register(
    id="Oamt-Velocity-Flat-G1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_G1}:G1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

for _robot, _module in (("AnymalD", _RWM), ("G1", _G1)):
    for _phase in ("WorldModel", "Imagination"):
        gym.register(
            id=f"Oamt-Velocity-Flat-{_robot}-{_phase}",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "default_agent": "rsl_rl",
                "env_cfg_entry_point": f"{_module}:{_robot}Flat{_phase}EnvCfg",
                "rsl_rl_cfg_entry_point": f"{_module}:{_robot}Flat{_phase}RunnerCfg",
                # RWM-U offline (`oamt-rwm offline`) reads the Imagination task's env config
                **(
                    {"rsl_rl_offline_cfg_entry_point": f"{_module}:{_robot}FlatOfflineRunnerCfg"}
                    if _phase == "Imagination"
                    else {}
                ),
            },
        )

_VARIANTS = {  # variant: its env and runner configs
    "Rough": ("RoughPrivileged", "RoughPrivilegedPPORunner"),
    # the mirrored samples have no mirrored privileged observations, so here the critic reads the policy's
    "Rough-Sym": ("Rough", "RoughSymPPORunner"),
    "Rough-Perceptive": ("RoughPerceptive", "RoughPerceptivePPORunner"),
    "Rough-Rma": ("RoughPrivileged", "RoughRmaPPORunner"),
    "Rough-Rma-Adapt": ("RoughRmaAdapt", "RoughRmaAdaptRunner"),
    "Rough-RandFriction": (
        "RoughRandFrictionPrivileged",
        "RoughRandFrictionPrivilegedPPORunner",
    ),
    "Rough-RandFriction-Sym": ("RoughRandFriction", "RoughRandFrictionSymPPORunner"),
    "Rough-RandFriction-Rma": ("RoughRandFrictionPrivileged", "RoughRandFrictionRmaPPORunner"),
    "Rough-RandFriction-Rma-Adapt": (
        "RoughRandFrictionRmaAdapt",
        "RoughRandFrictionRmaAdaptRunner",
    ),
}
for _robot, _variant, (_env, _runner) in [
    ("AnymalD", "Flat", ("Flat", "FlatPPORunner")),
    ("AnymalD", "Flat-Sym", ("Flat", "FlatSymPPORunner")),
    *((_robot, *_item) for _robot in ("AnymalD", "G1") for _item in _VARIANTS.items()),
]:
    _cfg = f"{_G1_BENCH}:G1Bench" if _robot == "G1" else f"{_BENCH}:Bench"
    gym.register(
        id=f"Oamt-Bench-{_variant}-{_robot}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"{_cfg}{_env}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{_cfg}{_runner}Cfg",
        },
    )

# RWM and RWM-U on the rough terrain: phase 1 and phase 2 (imagination)
for _task_id, _env, _runner in [
    ("Oamt-Bench-Rough-Rwm-AnymalD", "BenchRoughRwmEnvCfg", "BenchRoughRwmRunnerCfg"),
    (
        "Oamt-Bench-Rough-Rwm-Imagination-AnymalD",
        "BenchRoughRwmImaginationEnvCfg",
        "BenchRoughRwmImaginationRunnerCfg",
    ),
    ("Oamt-Bench-Rough-RwmU-AnymalD", "BenchRoughRwmEnvCfg", "BenchRoughRwmURunnerCfg"),
    (
        "Oamt-Bench-Rough-RwmU-Imagination-AnymalD",
        "BenchRoughRwmImaginationEnvCfg",
        "BenchRoughRwmUImaginationRunnerCfg",
    ),
]:
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"{_RWM}:{_env}",
            "rsl_rl_cfg_entry_point": f"{_RWM}:{_runner}",
        },
    )


def _lazy_cfg(entry: str, *args: object) -> Callable[[], object]:
    """`entry` (module:function) called with `args`, imported only when the task is made."""
    module, name = entry.split(":")
    return lambda: getattr(importlib.import_module(module), name)(*args)


def arena_task(kind: str, ground: str, robot: str = "AnymalD") -> str:
    """Task id of the arena `kind` (Paths or Tracking) on `ground` for `robot`."""
    return f"Oamt-Arena-{kind}-{ground.title().replace('_', '')}-{robot}"


def material_task(ground: str, long: bool = False, robot: str = "AnymalD") -> str:
    """Task id of `ground`'s material-suite strip, or with `long` its long-pit strip, for `robot`."""
    return f"Oamt-Strip-{'Long-' if long else ''}{ground.title().replace('_', '')}-{robot}"


_G1_RUNNER = f"{_G1_BENCH}:G1BenchRoughPPORunnerCfg"
# the strip and course tasks' runner, per robot
_WALK_RUNNER = {"AnymalD": f"{_BENCH}:BenchFlatPPORunnerCfg", "G1": _G1_RUNNER}
_STRIP, _COURSE, _ARENA = (
    "oamt.strip.crossing_env:StripEnv",
    "oamt.course.course_env:CourseEnv",
    "oamt.arena.arena_env:ArenaEnv",
)
for _id, _entry, _cfg, _runner in [
    *(
        (
            f"Oamt-{_tiles}-{_robot}",
            "oamt.tiles.tiles_env:TilesEnv",
            f"oamt.tiles.env:{_prefix}{_tiles}EnvCfg",
            _WALK_RUNNER[_robot],
        )
        for _tiles in ("RoughTiles", "BlockTiles")
        for _robot, _prefix in (("AnymalD", ""), ("G1", "G1"))
    ),
    ("Oamt-Strip-AnymalD", _STRIP, "oamt.strip.env:StripEnvCfg", _WALK_RUNNER["AnymalD"]),
    ("Oamt-Course-AnymalD", _COURSE, "oamt.course.env:CourseEnvCfg", _WALK_RUNNER["AnymalD"]),
    ("Oamt-Strip-G1", _STRIP, "oamt.strip.env:G1StripEnvCfg", _G1_RUNNER),
    ("Oamt-Course-G1", _COURSE, "oamt.course.env:G1CourseEnvCfg", _G1_RUNNER),
]:
    gym.register(
        id=_id,
        entry_point=_entry,
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": _cfg,
            "rsl_rl_cfg_entry_point": _runner,
        },
    )


for _ground in (g for g in PITS if g != "gravel"):  # gravel runs on PhysX: `arena_env_cfg`
    # the arena as a place to learn: record with `oamt-rwm record`, adapt a rough RWM-U checkpoint
    gym.register(
        id=f"Oamt-Arena-{_ground.title().replace('_', '')}-AnymalD-WorldModel",
        entry_point=_ARENA,
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": _lazy_cfg(
                "oamt.arena.env:arena_env_cfg", _ground, "AnymalD", True
            ),
            "rsl_rl_cfg_entry_point": f"{_RWM}:BenchRoughRwmURunnerCfg",
        },
    )

for _robot, _runner in _WALK_RUNNER.items():
    for _ground in PITS:
        for _kind, _entry, _cfg in [
            ("Paths", "oamt.arena.path_env:PathEnv", "oamt.arena.path_task:paths_env_cfg"),
            (
                "Tracking",
                "oamt.arena.profile_env:ProfileEnv",
                "oamt.arena.profile_task:profiles_env_cfg",
            ),
        ]:
            gym.register(
                id=arena_task(_kind, _ground, _robot),
                entry_point=_entry,
                disable_env_checker=True,
                kwargs={
                    "default_agent": "rsl_rl",
                    "env_cfg_entry_point": _lazy_cfg(_cfg, _ground, _robot),
                    "rsl_rl_cfg_entry_point": _runner,
                },
            )
        gym.register(
            id=f"Oamt-Arena-{_ground.title().replace('_', '')}-{_robot}",
            entry_point=_ARENA,
            disable_env_checker=True,
            kwargs={
                "default_agent": "rsl_rl",
                "env_cfg_entry_point": _lazy_cfg("oamt.arena.env:arena_env_cfg", _ground, _robot),
                "rsl_rl_cfg_entry_point": _runner,
            },
        )
        for _long in (False, True):
            gym.register(
                id=material_task(_ground, _long, _robot),
                entry_point=_STRIP,
                disable_env_checker=True,
                kwargs={
                    "default_agent": "rsl_rl",
                    "env_cfg_entry_point": _lazy_cfg(
                        "oamt.strip.env:material_env_cfg", _ground, _long, _robot
                    ),
                    "rsl_rl_cfg_entry_point": _runner,
                },
            )

# Safe eps: the eps-conditioned rough task (fixed eps: `env.commands.eps.eps_range=[e,e]`) and its evaluation grounds
_EPS = "oamt.safe_eps.tasks"
for _id, _cfg in [
    ("Oamt-Eps-Rough-AnymalD", f"{_EPS}:EpsRoughEnvCfg"),
    ("Oamt-Eps-Rough-Adversarial-AnymalD", f"{_EPS}:EpsRoughAdversarialEnvCfg"),
    ("Oamt-Eps-Rough-FixedFriction-AnymalD", f"{_EPS}:EpsRoughFixedFrictionEnvCfg"),
    *(
        (f"Oamt-Eps-Eval-{_ground}-AnymalD", f"{_EPS}:EpsEval{_ground}EnvCfg")
        for _ground in ("Flat", "Rough", "Slippery", "Heavy", "Soft", "Lane")
    ),
]:
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": _cfg,
            "rsl_rl_cfg_entry_point": f"{_EPS}:EpsPPORunnerCfg",
        },
    )
for _ground in ("foam", "snow", "mud", "ice"):
    gym.register(
        id=f"Oamt-Eps-Arena-{_ground.title()}-AnymalD",
        entry_point=_ARENA,
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": _lazy_cfg(f"{_EPS}:eps_arena_env_cfg", _ground),
            "rsl_rl_cfg_entry_point": f"{_EPS}:EpsPPORunnerCfg",
        },
    )
