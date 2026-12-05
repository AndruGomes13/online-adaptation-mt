"""Gym registrations. Importing this module registers every task."""

from collections.abc import Callable

import gymnasium as gym

from oamt.strip.layout import PITS

_RWM = "oamt.tasks.anymal_d.rwm"
_BENCH = "oamt.tasks.anymal_d.bench"
_RMA = "oamt.tasks.anymal_d.rma"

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
    id="Oamt-Velocity-Flat-AnymalD-Pretrain",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_RWM}:AnymalDFlatPretrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_RWM}:AnymalDFlatPPOPretrainRunnerCfg",
    },
)

gym.register(
    id="Oamt-Velocity-Flat-AnymalD-Finetune",
    entry_point="oamt.rwm.envs.anymal_d_manager_based_mbrl_env:ANYmalDManagerBasedMBRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_RWM}:AnymalDFlatFinetuneEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_RWM}:AnymalDFlatPPOFinetuneRunnerCfg",
    },
)

for _module, _variant, _runner in [
    (_BENCH, "Flat", "FlatPPORunner"),
    (_BENCH, "Compliant", "CompliantPPORunner"),
    (_BENCH, "Compliant-Hard", "CompliantPPORunner"),
    (_BENCH, "Compliant-Soft", "CompliantPPORunner"),
    (_BENCH, "Rough", "RoughPPORunner"),
    (_BENCH, "Mixed", "MixedPPORunner"),
    (_RMA, "Compliant-Rma", "CompliantRmaPPORunner"),
    (_RMA, "Compliant-Rma-Adapt", "CompliantRmaAdaptRunner"),
]:
    gym.register(
        id=f"Oamt-Bench-{_variant}-AnymalD",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"{_module}:Bench{_variant.replace('-', '')}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{_module}:Bench{_runner}Cfg",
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


def _material_cfg(ground: str) -> Callable[[], object]:
    def cfg() -> object:
        from oamt.strip.env import material_env_cfg  # noqa: PLC0415  # loads the configs only when used

        return material_env_cfg(ground)

    return cfg


for _ground in PITS:
    gym.register(
        id=f"Oamt-Strip-{_ground.title().replace('_', '')}-AnymalD",
        entry_point="oamt.strip.crossing_env:StripEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": _material_cfg(_ground),
            "rsl_rl_cfg_entry_point": f"{_BENCH}:BenchFlatPPORunnerCfg",
        },
    )
