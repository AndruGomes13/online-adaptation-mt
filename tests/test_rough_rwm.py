"""The rough RWM tasks train like the rough PPO benchmark, and the RWM-U settings stay in their own configs."""

from dataclasses import fields

from isaaclab.utils import class_to_dict
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from oamt.tasks.anymal_d.bench import BenchRoughPPORunnerCfg
from oamt.tasks.anymal_d.rwm import (
    ROUGH_STATE_STD,
    STATE_STD,
    AnymalDFlatWorldModelRunnerCfg,
    BenchRoughRwmImaginationRunnerCfg,
    BenchRoughRwmRunnerCfg,
    BenchRoughRwmUImaginationRunnerCfg,
    BenchRoughRwmURunnerCfg,
)
from oamt.tasks.rma import PRIVILEGED_OBS_GROUPS


def test_the_critic_is_privileged_in_phase_1_and_blind_in_imagination() -> None:
    assert BenchRoughRwmURunnerCfg().obs_groups["critic"] == PRIVILEGED_OBS_GROUPS["critic"]
    assert BenchRoughRwmUImaginationRunnerCfg().obs_groups["critic"] == ["policy"]


def test_rough_rwm_trains_like_the_ppo_benchmark() -> None:
    ppo = BenchRoughPPORunnerCfg()
    for cfg in (BenchRoughRwmRunnerCfg(), BenchRoughRwmUImaginationRunnerCfg()):
        assert class_to_dict(cfg.actor) == class_to_dict(ppo.actor)
        assert class_to_dict(cfg.critic) == class_to_dict(ppo.critic)
        assert (cfg.max_iterations, cfg.num_steps_per_env) == (
            ppo.max_iterations,
            ppo.num_steps_per_env,
        )
        for f in fields(RslRlPpoAlgorithmCfg):
            if f.name != "class_name":
                assert getattr(cfg.algorithm, f.name) == getattr(ppo.algorithm, f.name), f.name


def test_rwm_u_settings_stay_in_their_configs() -> None:
    # the runners share one algorithm default; building RWM-U first must not leak into the others
    rwm_u, rwm_u_imagined = BenchRoughRwmURunnerCfg(), BenchRoughRwmUImaginationRunnerCfg()
    for cfg in (rwm_u, rwm_u_imagined):
        assert cfg.algorithm.world_model_cfg.model.ensemble_size == 5
    assert rwm_u.algorithm.uncertainty_penalty_weight == 0.0
    assert rwm_u_imagined.algorithm.uncertainty_penalty_weight < 0.0
    assert rwm_u.algorithm.num_imagined_envs == 0 < rwm_u_imagined.algorithm.num_imagined_envs
    for cfg in (
        BenchRoughRwmRunnerCfg(),
        BenchRoughRwmImaginationRunnerCfg(),
        AnymalDFlatWorldModelRunnerCfg(),
    ):
        assert cfg.algorithm.world_model_cfg.model.ensemble_size == 1
        assert cfg.algorithm.uncertainty_penalty_weight == 0.0
    flat, rough = AnymalDFlatWorldModelRunnerCfg(), BenchRoughRwmRunnerCfg()
    assert flat.algorithm.world_model_cfg.model.state_std == list(STATE_STD)
    assert rough.algorithm.world_model_cfg.model.state_std == list(ROUGH_STATE_STD)
