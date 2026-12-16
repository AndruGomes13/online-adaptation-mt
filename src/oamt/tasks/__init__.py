"""Gym registrations. Importing this module registers every task."""

import importlib
from collections.abc import Callable

import gymnasium as gym

from oamt.strip.layout import PITS

_RWM = "oamt.tasks.anymal_d.rwm"
_G1 = "oamt.tasks.g1.rwm"
_G1_VARIED = "oamt.tasks.g1.varied_rwm"
_BENCH = "oamt.tasks.anymal_d.bench"
_RMA = "oamt.tasks.anymal_d.rma"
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

for _module, _prefix, _robot, _variant, _runner in [
    (_BENCH, "Bench", "AnymalD", "Flat", "FlatPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Flat-Sym", "FlatSymPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Flat-Varied-Sym", "FlatVariedSymPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Compliant", "CompliantPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Compliant-Hard", "CompliantPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Compliant-Soft", "CompliantPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Rough", "RoughPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Mixed", "MixedPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Mixed-Perceptive", "MixedPerceptivePPORunner"),
    (_BENCH, "Bench", "AnymalD", "Mixed-Sym", "MixedSymPPORunner"),
    (_RMA, "Bench", "AnymalD", "Compliant-Rma", "CompliantRmaPPORunner"),
    (_RMA, "Bench", "AnymalD", "Compliant-Rma-Adapt", "CompliantRmaAdaptRunner"),
    (_RMA, "Bench", "AnymalD", "Mixed-Rma", "MixedRmaPPORunner"),
    (_RMA, "Bench", "AnymalD", "Mixed-Rma-Adapt", "MixedRmaAdaptRunner"),
    (_G1_BENCH, "G1Bench", "G1", "Flat-Varied-Sym", "FlatVariedSymPPORunner"),
    (_G1_BENCH, "G1Bench", "G1", "Mixed", "MixedPPORunner"),
    (_G1_BENCH, "G1Bench", "G1", "Mixed-Perceptive", "MixedPerceptivePPORunner"),
    (_G1_BENCH, "G1Bench", "G1", "Mixed-Sym", "MixedSymPPORunner"),
    (_G1_BENCH, "G1Bench", "G1", "Mixed-Rma", "MixedRmaPPORunner"),
    (_G1_BENCH, "G1Bench", "G1", "Mixed-Rma-Adapt", "MixedRmaAdaptRunner"),
]:
    gym.register(
        id=f"Oamt-Bench-{_variant}-{_robot}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"{_module}:{_prefix}{_variant.replace('-', '')}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{_module}:{_prefix}{_runner}Cfg",
        },
    )

# RWM and RWM-U on the Mixed terrain, phase 1 and phase 2 (imagination), and RWM-U's phase 1 on its flat tiles
for _task_id, _module, _env, _runner in [
    ("Oamt-Bench-Mixed-Rwm-AnymalD", _RWM, "BenchMixedRwmEnvCfg", "BenchMixedRwmRunnerCfg"),
    (
        "Oamt-Bench-Mixed-Rwm-Imagination-AnymalD",
        _RWM,
        "BenchMixedRwmImaginationEnvCfg",
        "BenchMixedRwmImaginationRunnerCfg",
    ),
    ("Oamt-Bench-Mixed-RwmU-AnymalD", _RWM, "BenchMixedRwmEnvCfg", "BenchMixedRwmURunnerCfg"),
    (
        "Oamt-Bench-Mixed-RwmU-Imagination-AnymalD",
        _RWM,
        "BenchMixedRwmImaginationEnvCfg",
        "BenchMixedRwmUImaginationRunnerCfg",
    ),
    (
        "Oamt-Bench-Flat-Varied-RwmU-AnymalD",
        _RWM,
        "BenchFlatVariedRwmEnvCfg",
        "BenchFlatVariedRwmURunnerCfg",
    ),
    (
        "Oamt-Bench-Flat-Varied-RwmU-G1",
        _G1_VARIED,
        "G1BenchFlatVariedRwmEnvCfg",
        "G1BenchFlatVariedRwmURunnerCfg",
    ),
    (
        "Oamt-Bench-Mixed-RwmU-G1",
        _G1_VARIED,
        "G1BenchMixedRwmEnvCfg",
        "G1BenchMixedRwmURunnerCfg",
    ),
]:
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"{_module}:{_env}",
            "rsl_rl_cfg_entry_point": f"{_module}:{_runner}",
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


_G1_RUNNER = f"{_G1_BENCH}:G1BenchMixedPPORunnerCfg"
# the strip and course tasks' runner, per robot
_WALK_RUNNER = {"AnymalD": f"{_BENCH}:BenchFlatPPORunnerCfg", "G1": _G1_RUNNER}
_TILES, _STRIP, _COURSE, _ARENA = (
    "oamt.mixed_tiles.tiles_env:TilesEnv",
    "oamt.strip.crossing_env:StripEnv",
    "oamt.course.course_env:CourseEnv",
    "oamt.arena.arena_env:ArenaEnv",
)
for _id, _entry, _cfg, _runner in [
    (
        "Oamt-Bench-Mixed-Tiles-AnymalD",
        _TILES,
        "oamt.mixed_tiles.env:MixedTilesEnvCfg",
        f"{_BENCH}:BenchMixedPPORunnerCfg",
    ),
    ("Oamt-Strip-AnymalD", _STRIP, "oamt.strip.env:StripEnvCfg", _WALK_RUNNER["AnymalD"]),
    ("Oamt-Course-AnymalD", _COURSE, "oamt.course.env:CourseEnvCfg", _WALK_RUNNER["AnymalD"]),
    ("Oamt-Bench-Mixed-Tiles-G1", _TILES, "oamt.mixed_tiles.env:G1MixedTilesEnvCfg", _G1_RUNNER),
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
    # the arena as a place to learn: record with `oamt-rwm record`, adapt an RWM-U phase-1 checkpoint
    for _robot, _phase, _runner in (
        ("AnymalD", "WorldModel", f"{_RWM}:BenchMixedRwmURunnerCfg"),
        ("AnymalD", "Adapt", f"{_RWM}:ArenaAdaptRunnerCfg"),
        ("G1", "WorldModel", f"{_G1_VARIED}:G1BenchFlatVariedRwmURunnerCfg"),
        ("G1", "Adapt", f"{_G1_VARIED}:G1ArenaAdaptRunnerCfg"),
    ):
        gym.register(
            id=f"Oamt-Arena-{_ground.title().replace('_', '')}-{_robot}-{_phase}",
            entry_point=_ARENA,
            disable_env_checker=True,
            kwargs={
                "default_agent": "rsl_rl",
                "env_cfg_entry_point": _lazy_cfg(
                    "oamt.arena.env:arena_env_cfg", _ground, _robot, True
                ),
                "rsl_rl_cfg_entry_point": _runner,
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
