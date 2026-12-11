"""The Mixed per-tile task: everything random off, and the per-group statistics of its episode records."""

import math

import pytest
from isaaclab.managers import ObservationGroupCfg

from oamt.mixed_tiles.env import MixedTilesEnvCfg
from oamt.mixed_tiles.tiles_env import TilesEnv


def test_tiles_task_holds_the_rma_groups_without_noise() -> None:
    cfg = MixedTilesEnvCfg()
    groups = {n: g for n, g in vars(cfg.observations).items() if isinstance(g, ObservationGroupCfg)}
    assert {"policy", "history", "env_factors"} <= set(groups)
    assert not any(g.enable_corruption for g in groups.values())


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


def test_episode_log_also_groups_the_flat_tiles_by_friction() -> None:
    def rec(group: str, friction: str | None, fell: bool) -> dict[str, object]:
        return {
            "group": group,
            "friction_group": friction,
            "fell": fell,
            "lin_vel_err": 0.1,
            "yaw_rate_err": 0.1,
        }

    log = TilesEnv.episode_log(
        [rec("compliant rigid", "slippery mu=0.30", True), rec("compliant k=5e+03", "slippery mu=0.30", False),
         rec("compliant rigid", "not slippery", False), rec("stairs", None, False)]
    )  # fmt: skip
    assert log["Tiles/slippery mu=0.30/fell"] == 0.5
    assert log["Tiles/not slippery/fell"] == 0.0
    assert log["Tiles/compliant rigid/fell"] == 0.5
    assert log["Tiles/all/fell"] == 0.25
    assert not any(key.startswith("Tiles/None") for key in log)
