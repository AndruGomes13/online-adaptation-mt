"""Gym registrations. Importing this module registers every task."""

import gymnasium as gym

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

gym.register(
    id="Oamt-Bench-Mixed-AnymalD-Pretrain",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_RWM}:BenchMixedPretrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_RWM}:BenchMixedPretrainRunnerCfg",
    },
)

gym.register(
    id="Oamt-Bench-Mixed-AnymalD-Finetune",
    entry_point="oamt.rwm.envs.anymal_d_manager_based_mbrl_env:ANYmalDManagerBasedMBRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_RWM}:BenchMixedFinetuneEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_RWM}:BenchMixedFinetuneRunnerCfg",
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
    (_RMA, "Mixed-Rma", "MixedRmaPPORunner"),
    (_RMA, "Mixed-Rma-Adapt", "MixedRmaAdaptRunner"),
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
