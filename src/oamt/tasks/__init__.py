"""Gym registrations. Importing this module registers every task."""

import gymnasium as gym

_ANYMAL = "oamt.tasks.anymal_d"

gym.register(
    id="Oamt-Velocity-Flat-AnymalD",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_ANYMAL}:AnymalDFlatEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg:AnymalDFlatPPORunnerCfg",
    },
)

gym.register(
    id="Oamt-Velocity-Flat-AnymalD-Pretrain",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_ANYMAL}:AnymalDFlatPretrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_ANYMAL}:AnymalDFlatPPOPretrainRunnerCfg",
    },
)

gym.register(
    id="Oamt-Velocity-Flat-AnymalD-Finetune",
    entry_point="oamt.rwm.envs.anymal_d_manager_based_mbrl_env:ANYmalDManagerBasedMBRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{_ANYMAL}:AnymalDFlatFinetuneEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_ANYMAL}:AnymalDFlatPPOFinetuneRunnerCfg",
    },
)

for _variant, _runner in [
    ("Flat", "FlatPPORunner"),
    ("Compliant", "CompliantPPORunner"),
    ("Compliant-Hard", "CompliantPPORunner"),
    ("Compliant-Soft", "CompliantPPORunner"),
    ("Rough", "RoughPPORunner"),
    ("Mixed", "MixedPPORunner"),
    ("Compliant-Rma", "CompliantRmaPPORunner"),
    ("Compliant-Rma-Adapt", "CompliantRmaAdaptRunner"),
]:
    gym.register(
        id=f"Oamt-Bench-{_variant}-AnymalD",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"{_ANYMAL}:Bench{_variant.replace('-', '')}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{_ANYMAL}:Bench{_runner}Cfg",
        },
    )
