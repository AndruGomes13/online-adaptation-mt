"""The Mixed per-tile task: everything random off, and the per-group statistics of its episode records."""

import math

import pytest
from isaaclab.managers import ObservationGroupCfg

from oamt.mixed_tiles.env import COMMANDS, MixedTilesEnvCfg
from oamt.mixed_tiles.tiles_env import TilesEnv


def test_tiles_task_turns_everything_random_off() -> None:
    cfg = MixedTilesEnvCfg()
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None and gen.seed == 0
    assert cfg.scene.num_envs == gen.num_rows * gen.num_cols * len(COMMANDS)
    groups = [g for g in vars(cfg.observations).values() if isinstance(g, ObservationGroupCfg)]
    assert {"policy", "history", "env_factors", "height_scan", "state"} <= set(
        vars(cfg.observations)
    )
    assert not any(g.enable_corruption for g in groups)
    events = cfg.events
    assert events.push_robot is None and events.add_base_mass is None and events.base_com is None
    assert events.physics_material.params["static_friction_range"] == (0.6, 0.6)
    assert cfg.curriculum.terrain_levels is None


def test_episode_log_counts_falls_and_averages_upright_errors() -> None:
    def rec(group: str, fell: bool, e: float) -> dict[str, object]:
        return {"group": group, "fell": fell, "lin_vel_err": e, "yaw_rate_err": 2 * e}

    log = TilesEnv.episode_log(
        [rec("stairs", True, 9.0), rec("stairs", False, 0.2), rec("compliant k=5e+03", False, 0.4),
         rec("slope", True, 1.0)]
    )  # fmt: skip
    assert log["Tiles/stairs/fell"] == 0.5
    assert log["Tiles/stairs/lin_vel_err"] == pytest.approx(0.2)
    assert log["Tiles/compliant k=5e+03/yaw_rate_err"] == pytest.approx(0.8)
    assert math.isnan(log["Tiles/slope/lin_vel_err"])  # no robot stayed up
    assert log["Tiles/all/fell"] == 0.5
    assert log["Tiles/all/lin_vel_err"] == pytest.approx(0.3)
