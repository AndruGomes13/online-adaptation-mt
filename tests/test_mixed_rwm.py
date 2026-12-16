"""The Mixed RWM tasks train like the Mixed PPO benchmark, and the RWM-U settings stay in their own configs."""

from dataclasses import fields

from isaaclab.utils import class_to_dict
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from oamt.tasks.anymal_d.bench import BenchMixedPPORunnerCfg
from oamt.tasks.anymal_d.rwm import (
    MIXED_STATE_STD,
    STATE_STD,
    AnymalDFlatWorldModelRunnerCfg,
    BenchMixedRwmImaginationEnvCfg,
    BenchMixedRwmImaginationRunnerCfg,
    BenchMixedRwmRunnerCfg,
    BenchMixedRwmUImaginationRunnerCfg,
    BenchMixedRwmURunnerCfg,
)
from oamt.tasks.g1.bench import G1BenchMixedPPORunnerCfg
from oamt.tasks.g1.rwm import STATE_MEAN, G1FlatWorldModelRunnerCfg
from oamt.tasks.g1.varied_rwm import G1ArenaAdaptRunnerCfg, G1BenchFlatVariedRwmURunnerCfg


def test_mixed_rwm_trains_like_the_ppo_benchmark() -> None:
    ppo = BenchMixedPPORunnerCfg()
    for cfg in (BenchMixedRwmRunnerCfg(), BenchMixedRwmUImaginationRunnerCfg()):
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
    rwm_u, rwm_u_imagined = BenchMixedRwmURunnerCfg(), BenchMixedRwmUImaginationRunnerCfg()
    for cfg in (rwm_u, rwm_u_imagined):
        assert cfg.algorithm.world_model_cfg.model.ensemble_size == 5
    assert rwm_u.algorithm.uncertainty_penalty_weight == 0.0
    assert rwm_u_imagined.algorithm.uncertainty_penalty_weight < 0.0
    assert rwm_u.algorithm.num_imagined_envs == 0 < rwm_u_imagined.algorithm.num_imagined_envs
    for cfg in (
        BenchMixedRwmRunnerCfg(),
        BenchMixedRwmImaginationRunnerCfg(),
        AnymalDFlatWorldModelRunnerCfg(),
    ):
        assert cfg.algorithm.world_model_cfg.model.ensemble_size == 1
        assert cfg.algorithm.uncertainty_penalty_weight == 0.0
    flat, mixed = AnymalDFlatWorldModelRunnerCfg(), BenchMixedRwmRunnerCfg()
    assert flat.algorithm.world_model_cfg.model.state_std == list(STATE_STD)
    assert mixed.algorithm.world_model_cfg.model.state_std == list(MIXED_STATE_STD)


def test_mixed_imagination_has_a_real_env_on_every_column() -> None:
    cfg = BenchMixedRwmImaginationEnvCfg()
    generator = cfg.scene.terrain.terrain_generator
    assert generator is not None
    assert cfg.scene.num_envs == generator.num_cols
    assert cfg.curriculum.terrain_levels is not None
    assert cfg.compute_final_obs


def test_the_g1s_varied_rwm_u_trains_like_its_ppo_benchmark() -> None:
    ppo, phase_1, adapt = (
        G1BenchMixedPPORunnerCfg(),
        G1BenchFlatVariedRwmURunnerCfg(),
        G1ArenaAdaptRunnerCfg(),
    )
    for cfg in (phase_1, adapt):
        assert class_to_dict(cfg.actor) == class_to_dict(ppo.actor)
        model = cfg.algorithm.world_model_cfg.model
        assert model.ensemble_size == 5
        assert len(model.state_mean) == len(model.state_std) == len(STATE_MEAN)
    assert phase_1.algorithm.num_imagined_envs == phase_1.algorithm.anchor_weight == 0
    assert adapt.algorithm.load_policy
    # the flat runner shares the algorithm default
    assert G1FlatWorldModelRunnerCfg().algorithm.world_model_cfg.model.state_mean == STATE_MEAN
