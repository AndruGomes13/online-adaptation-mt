"""Runner and algorithm configs for MBPO-PPO (upstream `mbrl/rl/rsl_rl/rl_cfg.py`, on rsl_rl 6 config classes)."""

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RslRlSystemDynamicsCfg:
    ensemble_size: int = MISSING
    history_horizon: int = MISSING
    architecture_config: dict = MISSING
    freeze_auxiliary: bool = MISSING


@configclass
class RslRlNormalizerCfg:
    mean: list[float] = MISSING
    std: list[float] = MISSING


@configclass
class RslRlMbrlImaginationCfg:
    num_envs: int = MISSING
    num_steps_per_env: int = MISSING
    max_episode_length: int = MISSING
    command_resample_interval_range: list[int] | None = MISSING
    uncertainty_penalty_weight: float = MISSING
    state_normalizer: RslRlNormalizerCfg = MISSING
    action_normalizer: RslRlNormalizerCfg = MISSING


@configclass
class RslRlMbrlPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "oamt.rwm.algorithms.mbpo_ppo:MBPOPPO"
    system_dynamics_learning_rate: float = MISSING
    system_dynamics_weight_decay: float = MISSING
    system_dynamics_forecast_horizon: int = MISSING
    system_dynamics_loss_weights: dict[str, float] = MISSING
    system_dynamics_num_mini_batches: int = MISSING
    system_dynamics_mini_batch_size: int = MISSING
    system_dynamics_replay_buffer_size: int = MISSING
    system_dynamics_num_eval_trajectories: int = MISSING
    system_dynamics_len_eval_trajectory: int = MISSING
    system_dynamics_eval_traj_noise_scale: list[float] = MISSING


@configclass
class RslRlMbrlOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name: str = "oamt.rwm.runners.mbpo_on_policy_runner:MBPOOnPolicyRunner"
    algorithm: RslRlMbrlPpoAlgorithmCfg = MISSING
    system_dynamics: RslRlSystemDynamicsCfg = MISSING
    imagination: RslRlMbrlImaginationCfg = MISSING
    load_system_dynamics: bool = False
    system_dynamics_load_path: str | None = None
    system_dynamics_warmup_iterations: int = 0
