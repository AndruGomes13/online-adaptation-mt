"""The benchmark's figures and tables: what they read from the result rows."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "benchmark"))

import plot  # noqa: E402
from plot import NO_RESPONSE, add_segment_metrics, bootstrap, tile_table  # noqa: E402

RUN = {"condition": "friction_0.3", "method": "ppo", "train_seed": 0, "eval_seed": 42}
NAN = math.nan


def test_show_a_method_without_slab_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = RUN | {"robot": "AnymalD", "checkpoint_hash": "abc", "episode": 0}
    slab = run | {
        "family": "friction",
        "friction": 0.3,
        "profile": "straight",
        "energy_per_weight_m": 4.0,
        "foot_slip_m": 0.5,
        "distance_m": 2.0,
        "fell": False,
        "success": True,
    }
    strip = run | {
        "condition": "short_snow",
        "family": "short",
        "method": "adapt_snow",
        "success": True,
    }
    segments = [
        run
        | {
            "command": command,
            "speed_error_mps": 0.1,
            "yaw_rate_error_radps": 0.0,
            "response_s": 0.5,
        }
        for command in ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    ]
    monkeypatch.setattr(plot, "load", lambda _: {"episodes": [slab, strip], "segments": segments})

    plot.main(tmp_path, show=["adapt_snow"])

    report = tmp_path / "report-AnymalD"
    assert (report / "success.png").is_file()
    assert pd.read_csv(report / "slab.csv").method.unique().tolist() == ["ppo"]
    assert not (report / "slab.png").exists()
    with pytest.raises(SystemExit, match="the methods are .*adapt_snow"):
        plot.main(tmp_path, show=["adapt_mud"])


def test_curve_cutoff_counts_episodes_without_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = RUN | {"condition": "long_ice", "family": "long", "ground": "ice"}
    episodes = pd.DataFrame([run | {"episode": i} for i in range(6)])
    curves = pd.DataFrame(
        [
            run | {"episode": i, "x_m": x, "speed_error_mps": 0.2}
            for x, count in [(-1.0, 3), (-0.5, 2)]
            for i in range(count)
        ]
    )

    def check_curve(fig: plot.plt.Figure, _path: Path) -> None:
        try:
            assert fig.axes[0].lines[0].get_xdata().tolist() == [-1.0]
        finally:
            plot.plt.close(fig)

    monkeypatch.setattr(plot, "save", check_curve)
    plot.curve(curves, episodes, {"ppo": 1}, tmp_path / "curve.png")


def test_unfinished_commands_count_as_standing_still_and_turning_leaves_the_cost() -> None:
    episodes = pd.DataFrame(
        [
            RUN
            | {"episode": 0, "profile": "circle", "energy_per_weight_m": 4.0, "foot_slip_m": 1.0},
            RUN | {"episode": 1, "profile": "turn", "energy_per_weight_m": 2.0, "foot_slip_m": 0.5},
        ]
    )
    segment = ("command", "speed_error_mps", "yaw_rate_error_radps", "response_s")
    segments = pd.DataFrame(
        [
            RUN | {"episode": 0} | dict(zip(segment, values, strict=True))
            for values in [
                ([0.0, 0.0, 0.0], 0.02, 0.01, NAN),  # the stand
                ([1.0, 0.0, 0.5], 0.1, -0.05, 0.6),
                ([0.5, 0.0, 0.0], NAN, NAN, NAN),  # fell before it
            ]
        ]
        + [
            RUN | {"episode": 1} | dict(zip(segment, values, strict=True))
            for values in [([0.0, 0.0, 0.0], 0.0, 0.0, NAN), ([0.0, 0.0, 1.0], NAN, NAN, NAN)]
        ]
    )
    circle, turn = add_segment_metrics(episodes, segments).to_dict("records")
    assert circle["steady_error_mps"] == pytest.approx(0.1 + 0.5)
    assert circle["steady_command_mps"] == pytest.approx(1.0 + 0.5)
    assert circle["steady_yaw_error_radps"] == pytest.approx(0.05 + 0.0)
    assert circle["commands"] == 2
    assert circle["response_s"] == pytest.approx(0.6)
    assert circle["energy_per_weight_m"] == pytest.approx(4.0)
    assert turn["steady_yaw_error_radps"] == pytest.approx(1.0)
    assert turn["response_s"] == NO_RESPONSE
    assert math.isnan(turn["energy_per_weight_m"]) and math.isnan(turn["foot_slip_m"])


def test_a_ratio_is_of_sums_and_its_draws_stay_between_the_episodes() -> None:
    rows = pd.DataFrame(
        {"train_seed": [0, 0, 1, 1], "top": [1.0, 3.0, 2.0, 2.0], "bottom": [1.0, 1.0, 2.0, 2.0]}
    )
    value, draws = bootstrap(rows, "top", "bottom")
    assert value == pytest.approx(8.0 / 6.0)
    assert np.all((draws >= 1.0) & (draws <= 3.0))
    constant, still = bootstrap(rows.assign(top=rows.bottom), "top", "bottom")
    assert constant == pytest.approx(1.0) and np.allclose(still, 1.0)


def test_tiles_are_summarized_one_by_one() -> None:
    episodes = pd.DataFrame(
        {
            "condition": "blocks_physx",
            "method": "ppo",
            "groups": [["rigid", "mu=0.30"], ["rigid", "mu=0.30"], ["k=5e+03", "mu=0.80-0.60"]],
            "fell": [True, False, False],
            "lin_vel_error_mps": [0.2, 0.4, 0.1],
        }
    )
    table = tile_table(episodes).set_index("tile")
    assert table.loc["rigid mu=0.30", "episodes"] == 2
    assert table.loc["rigid mu=0.30", "falls"] == pytest.approx(0.5)
    assert table.loc["rigid mu=0.30", "speed_error_mps"] == pytest.approx(0.3)
    assert table.loc["k=5e+03 mu=0.80-0.60", "falls"] == 0.0
