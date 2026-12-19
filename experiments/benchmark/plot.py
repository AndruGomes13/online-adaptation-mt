# /// script
# requires-python = ">=3.12"
# dependencies = ["cyclopts", "matplotlib", "pandas"]
# ///
"""Plot the benchmark's results and save its tables as CSV. Needs no Isaac Lab, so it runs on any machine.

Run: `uv run experiments/benchmark/plot.py logs/benchmark/v1 [--robot G1]`
"""

from collections.abc import Mapping
from pathlib import Path

import cyclopts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # ty: ignore[import-not-found]  # this script's own environment has it
from matplotlib.colors import LinearSegmentedColormap
from results import load

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#84b9f3", "#257de0", "#0e3d7e"])
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams |= {
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlelocation": "left",
    "font.size": 9,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}
app = cyclopts.App(help=__doc__)


def interval(values: pd.Series, seeds: pd.Series) -> tuple[float, float, float]:
    """The mean and its 95% bootstrap interval, resampling the training seeds, then each one's episodes.

    With one training seed the interval is the evaluation's noise only.
    """
    rng = np.random.default_rng(0)
    groups = [g.dropna().to_numpy(float) for _, g in values.groupby(seeds)]
    groups = [g for g in groups if len(g)]
    if not groups:
        return np.nan, np.nan, np.nan
    means = [
        np.concatenate([rng.choice(groups[i], len(groups[i])) for i in picks]).mean()
        for picks in rng.integers(len(groups), size=(1000, len(groups)))
    ]
    return np.concatenate(groups).mean(), *np.quantile(means, [0.025, 0.975])


def overview(episodes: pd.DataFrame, methods: Mapping[str, int], path: Path) -> None:
    """Success rate of every method in every condition."""
    conditions = episodes.groupby("condition").family.first().sort_values(kind="stable").index
    table = episodes.pivot_table(index="condition", columns="method", values="success")
    table = table.reindex(index=conditions, columns=list(methods)) * 100
    # the fewest episodes behind a cell of each row
    count = episodes.groupby(["condition", "method"]).size().groupby("condition").min()
    fig, ax = plt.subplots(figsize=(2.5 + 1.1 * len(methods), 1.2 + 0.28 * len(table)))
    ax.imshow(table, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
    for (row, column), known in np.ndenumerate(table.notna().to_numpy()):
        if known:
            value = float(table.iat[row, column])
            color = "white" if value > 55 else INK
            ax.text(column, row, f"{value:.3g}", ha="center", va="center", color=color)
    ax.set_xticks(range(len(methods)), list(methods), rotation=30, ha="left")
    ax.set_yticks(range(len(table)), [f"{c} (n = {count[c]})" for c in table.index])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(len(methods) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(table) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Success [% of episodes]")
    save(fig, path)


def metric(episodes: pd.DataFrame, name: str, methods: Mapping[str, int], path: Path) -> None:
    """`name` per condition and method, one panel per family, with 95% intervals."""
    data = episodes.dropna(subset=[name])
    families = sorted(data.family.unique())
    fig, axes = plt.subplots(
        1, len(families), figsize=(2.6 * len(families) + 1, 4), sharex=True, squeeze=False
    )
    for ax, family in zip(axes[0], families, strict=True):
        panel = data[data.family == family]
        rows = sorted(panel.condition.unique(), reverse=True)
        for k, method in enumerate(methods):
            offset = 0.6 * ((k + 0.5) / len(methods) - 0.5)
            for y, row in enumerate(rows):
                cell = panel[(panel.condition == row) & (panel.method == method)]
                mean, low, high = interval(cell[name], cell.train_seed)
                ax.plot([low, high], [y - offset] * 2, color=COLORS[k], linewidth=2)
                ax.plot(mean, y - offset, "o", color=COLORS[k], markeredgecolor="white")
        ax.set_yticks(range(len(rows)), rows)
        ax.set_title(family)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.supxlabel(
        f"{name}, mean and 95% bootstrap interval (none if all episodes agree)",
        color=MUTED,
        fontsize=9,
    )
    legend(fig, methods)
    save(fig, path)


def curve(curves: pd.DataFrame, methods: Mapping[str, int], path: Path) -> None:
    """Speed error by distance into the long strips' pit (from x = 0), over the robots that got that far.

    A line ends where fewer than half of its robots are left: the rest are mostly the better ones.
    """
    data = curves[curves.family == "long"]
    grounds = sorted(data.ground.unique())
    fig, axes = plt.subplots(
        1, len(grounds), figsize=(2.4 * len(grounds) + 1, 2.8), sharey=True, squeeze=False
    )
    for ax, ground in zip(axes[0], grounds, strict=True):
        for k, method in enumerate(methods):
            cell = data[(data.ground == ground) & (data.method == method)]
            bins = cell.dropna(subset=["speed_error_mps"]).groupby("x_m").speed_error_mps
            line = bins.mean()[bins.count() >= bins.count().max() / 2]
            ax.plot(line.index, line, color=COLORS[k], linewidth=2)
        ax.axvline(0.0, color=MUTED, linewidth=1)
        ax.set_title(ground)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    axes[0, 0].set_ylabel("speed error [m/s]")
    axes[0, 0].set_ylim(bottom=0)
    fig.supxlabel(
        "distance into the pit [m], while at least half of the robots are left",
        color=MUTED,
        fontsize=9,
    )
    legend(fig, methods)
    save(fig, path)


def legend(fig: plt.Figure, methods: Mapping[str, int]) -> None:
    """Names each method with its number of training seeds."""
    handles = [plt.Line2D([], [], color=COLORS[k], marker="o") for k in range(len(methods))]
    labels = [f"{method} (training seeds: {seeds})" for method, seeds in methods.items()]
    fig.legend(handles, labels, loc="outside upper left", ncols=4, frameon=False)


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(path)  # noqa: T201  # CLI report


@app.default
def main(results: Path, *, robot: str = "AnymalD") -> None:
    """Write the tables and figures of `robot`'s policies to `<results>/report-<robot>/`.

    Args:
        results: A version's results folder, e.g. `logs/benchmark/v1`.
        robot: The robot whose policies to show.
    """
    tables = {name: pd.DataFrame(rows) for name, rows in load(results).items()}
    tables = {name: t[t.robot == robot] for name, t in tables.items() if len(t)}
    if not len(tables.get("episodes", ())):
        raise SystemExit(f"no results for {robot} in {results}")
    out = results / f"report-{robot}"
    out.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    episodes = tables["episodes"]
    runs = episodes.groupby(["condition", "method", "train_seed"]).checkpoint_hash.nunique()
    if (mixed := runs[runs > 1]).any():
        raise SystemExit(
            "several checkpoints share a method and train_seed: rename the method or delete the old results\n"
            f"{mixed.to_string()}"
        )
    # each method's number of training seeds; its position here is its color in every figure
    methods = episodes.groupby("method").train_seed.nunique().to_dict()
    if len(methods) > len(COLORS):
        raise SystemExit(f"{len(methods)} methods, but colors for {len(COLORS)}: split the results")
    plt.rcParams["figure.constrained_layout.use"] = True
    overview(episodes, methods, out / "success.png")
    for name in ("fell", "lin_vel_error_mps", "yaw_rate_error_radps", "pits_cleared"):
        if name in episodes and episodes[name].notna().any():
            metric(episodes, name, methods, out / f"{name}.png")
    if "curve" in tables and (tables["curve"].family == "long").any():
        curve(tables["curve"], methods, out / "curve.png")


if __name__ == "__main__":
    app()
