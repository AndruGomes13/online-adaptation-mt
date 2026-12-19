"""The tiles tasks: everything random off, and the per-group statistics of their episode records."""

import math

import pytest
from isaaclab.managers import ObservationGroupCfg

from oamt.tiles.env import BlockTilesEnvCfg, RoughTilesEnvCfg, Tiles
from oamt.tiles.tiles_env import TilesEnv


@pytest.mark.parametrize("cfg", [RoughTilesEnvCfg(), BlockTilesEnvCfg()])
def test_every_policy_reads_its_groups_without_noise(cfg: Tiles) -> None:
    groups = {n: g for n, g in vars(cfg.observations).items() if isinstance(g, ObservationGroupCfg)}
    assert {"policy", "history", "perception"} <= set(groups)
    assert not any(g.enable_corruption for g in groups.values())


def test_episode_log_counts_falls_and_includes_failed_episodes_in_errors() -> None:
    def rec(groups: list[str], fell: bool, e: float) -> dict[str, object]:
        return {"groups": groups, "fell": fell, "lin_vel_err": e, "yaw_rate_err": 2 * e}

    log = TilesEnv.episode_log(
        [rec(["rigid", "mu=0.30"], True, 9.0), rec(["rigid", "mu=0.60"], False, 0.2),
         rec(["k=5e+03", "mu=0.30"], False, 0.4), rec(["slope"], True, math.nan)]
    )  # fmt: skip
    assert log["Tiles/rigid/fell"] == log["Tiles/mu=0.30/fell"] == 0.5
    assert log["Tiles/rigid/lin_vel_err"] == pytest.approx(4.6)
    assert log["Tiles/mu=0.30/yaw_rate_err"] == pytest.approx(9.4)
    assert math.isnan(log["Tiles/slope/lin_vel_err"])  # no finite tracking samples
    assert log["Tiles/all/fell"] == 0.5
    assert log["Tiles/all/lin_vel_err"] == pytest.approx(3.2)
