"""Gym registrations. Importing this module registers every task."""

from collections.abc import Callable

import gymnasium as gym

from oamt.strip.layout import PITS

_RWM = "oamt.tasks.anymal_d.rwm"
_G1 = "oamt.tasks.g1.rwm"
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
    (_BENCH, "Bench", "AnymalD", "Compliant", "CompliantPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Compliant-Hard", "CompliantPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Compliant-Soft", "CompliantPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Rough", "RoughPPORunner"),
    (_BENCH, "Bench", "AnymalD", "Mixed", "MixedPPORunner"),
    (_RMA, "Bench", "AnymalD", "Compliant-Rma", "CompliantRmaPPORunner"),
    (_RMA, "Bench", "AnymalD", "Compliant-Rma-Adapt", "CompliantRmaAdaptRunner"),
    (_RMA, "Bench", "AnymalD", "Mixed-Rma", "MixedRmaPPORunner"),
    (_RMA, "Bench", "AnymalD", "Mixed-Rma-Adapt", "MixedRmaAdaptRunner"),
    (_G1_BENCH, "G1Bench", "G1", "Mixed", "MixedPPORunner"),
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

# RWM and RWM-U on the Mixed terrain: phase 1 and phase 2 (imagination)
for _task_id, _env, _runner in [
    ("Oamt-Bench-Mixed-Rwm-AnymalD", "BenchMixedRwmEnvCfg", "BenchMixedRwmRunnerCfg"),
    (
        "Oamt-Bench-Mixed-Rwm-Imagination-AnymalD",
        "BenchMixedRwmImaginationEnvCfg",
        "BenchMixedRwmImaginationRunnerCfg",
    ),
    ("Oamt-Bench-Mixed-RwmU-AnymalD", "BenchMixedRwmEnvCfg", "BenchMixedRwmURunnerCfg"),
    (
        "Oamt-Bench-Mixed-RwmU-Imagination-AnymalD",
        "BenchMixedRwmImaginationEnvCfg",
        "BenchMixedRwmUImaginationRunnerCfg",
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

gym.register(
    id="Oamt-Bench-Mixed-Tiles-AnymalD",
    entry_point="oamt.mixed_tiles.tiles_env:TilesEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "oamt.mixed_tiles.env:MixedTilesEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_BENCH}:BenchMixedPPORunnerCfg",
    },
)

gym.register(
    id="Oamt-Strip-AnymalD",
    entry_point="oamt.strip.crossing_env:StripEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "oamt.strip.env:StripEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_BENCH}:BenchFlatPPORunnerCfg",
    },
)

gym.register(
    id="Oamt-Course-AnymalD",
    entry_point="oamt.course.course_env:CourseEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "oamt.course.env:CourseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_BENCH}:BenchFlatPPORunnerCfg",
    },
)


def _material_cfg(ground: str, long: bool) -> Callable[[], object]:
    def cfg() -> object:
        from oamt.strip.env import material_env_cfg  # noqa: PLC0415  # loads the configs only when used

        return material_env_cfg(ground, long)

    return cfg


def material_task(ground: str, long: bool = False) -> str:
    """Task id of `ground`'s material-suite strip, or with `long` its long-pit strip."""
    return f"Oamt-Strip-{'Long-' if long else ''}{ground.title().replace('_', '')}-AnymalD"


for _ground in PITS:
    for _long in (False, True):
        gym.register(
            id=material_task(_ground, _long),
            entry_point="oamt.strip.crossing_env:StripEnv",
            disable_env_checker=True,
            kwargs={
                "default_agent": "rsl_rl",
                "env_cfg_entry_point": _material_cfg(_ground, _long),
                "rsl_rl_cfg_entry_point": f"{_BENCH}:BenchFlatPPORunnerCfg",
            },
        )
