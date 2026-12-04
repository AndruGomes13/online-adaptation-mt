"""Simulator-free checks of the Mixed per-tile protocol statistics."""

import pytest

from oamt.cli.eval import group_stats


def test_group_stats_count_falls_and_average_upright_errors() -> None:
    def rec(terrain: str, k: float | None, fell: bool, e: float) -> dict[str, object]:
        return {
            "terrain": terrain,
            "stiffness": k,
            "fell": fell,
            "lin_vel_err": e,
            "yaw_rate_err": 2 * e,
        }

    stats = group_stats([rec("stairs", None, True, 9.0), rec("stairs", None, False, 0.2),
                         rec("compliant_flat", 5.0e3, False, 0.4), rec("compliant_flat", 0.0, False, 0.1)])  # fmt: skip
    assert stats["stairs"] == pytest.approx((0.5, 0.2, 0.4))
    assert stats["compliant k=5e+03"] == pytest.approx((0.0, 0.4, 0.8))
    assert stats["compliant rigid"] == pytest.approx((0.0, 0.1, 0.2))
    assert stats["all"][0] == pytest.approx(0.25)
