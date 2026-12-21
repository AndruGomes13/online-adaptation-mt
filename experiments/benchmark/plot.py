# /// script
# requires-python = ">=3.12"
# dependencies = ["cyclopts", "matplotlib", "pandas"]
# ///
"""Plot the benchmark's results and save its tables as CSV. Needs no Isaac Lab, so it runs on any machine.

Run: `uv run experiments/benchmark/plot.py logs/benchmark/v3 [--robot G1]`
"""

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import cyclopts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from results import load

COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
    "#191919",
    "#8c6d46",
]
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


def bootstrap(
    rows: pd.DataFrame, top: str, bottom: str | None = None, rng: np.random.Generator | None = None
) -> tuple[float, np.ndarray]:
    """The sum of `top` over the sum of `bottom` (default: the mean of `top`), and 1000 bootstrap draws of it.

    A draw resamples the training seeds, then each one's episodes within their command profile, if they have one: every
    run has the same profiles, so how they differ is no noise. With one training seed the draws show the evaluation's
    noise only. Without `rng`, the draws are the same on every call.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    rows = rows.dropna(subset=[top] if bottom is None else [top, bottom])
    if rows.empty:
        return np.nan, np.full(1000, np.nan)
    strata = rows.profile.fillna("") if "profile" in rows else pd.Series("", index=rows.index)
    seeds = rows.train_seed.unique()
    picks = rng.integers(len(seeds), size=(1000, len(seeds)))
    sums = np.zeros((1000, 2))
    for k, seed in enumerate(seeds):
        mine = rows.train_seed == seed
        for _, group in rows[mine].groupby(strata[mine]):
            over = np.ones(len(group)) if bottom is None else group[bottom].to_numpy(float)
            values = np.stack([group[top].to_numpy(float), over], axis=1)
            for slot in picks.T:  # a seed drawn twice has its episodes resampled twice
                draw = values[rng.integers(len(group), size=(1000, len(group)))].sum(axis=1)
                sums += (slot == k)[:, None] * draw
    total = len(rows) if bottom is None else rows[bottom].sum()
    return rows[top].sum() / total, sums[:, 0] / sums[:, 1]


def bounds(draws: np.ndarray) -> list[float]:
    return np.quantile(draws, [0.025, 0.975]).tolist()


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
    data = episodes[~episodes.family.isin(list(SLAB_FAMILIES))].dropna(subset=[name])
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
                mean, draws = bootstrap(cell, name)
                low, high = bounds(draws)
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


# the slab's metrics: each is the sum of one column over the sum of another, or the mean of one
SLAB = {
    "falls [share of runs]": ("fell", None),
    "steady speed error [share of command]": ("steady_error_mps", "steady_command_mps"),
    "steady yaw rate error [rad/s]": ("steady_yaw_error_radps", "commands"),
    "response to the first command [s]": ("response_s", None),
    "cost of transport": ("energy_per_weight_m", "distance_m"),
    "foot slip [m per m walked]": ("foot_slip_m", "distance_m"),
}
# [s] keep equal to `oamt.arena.profiles.RESPONSE_CAP`, which this script can't import
NO_RESPONSE = 2.0
SLAB_FAMILIES = {"friction": "PhysX", "pushed": "PhysX, with pushes", "newton": "Newton"}


def add_segment_metrics(episodes: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """`episodes` with what `SLAB` reads from a run's segments.

    Summed over the run's walks, the steady speed error and the commanded speed; summed over its commands other than
    standing still, the steady yaw rate error (its size) and their number; and the response to the profile's first
    command. A segment the run didn't finish counts as standing still and a missing response as the longest, or
    falling early would improve them. Turning on the spot has no distance, so it's left out of the metrics per
    distance.
    """
    run = ["condition", "method", "train_seed", "eval_seed", "episode"]
    speed = np.hypot(segments.command.str[0], segments.command.str[1])
    walks = segments.assign(steady_command_mps=speed)[speed > 0]
    error = walks.speed_error_mps.fillna(walks.steady_command_mps)
    sums = walks.assign(speed_error_mps=error).groupby(run)
    moving = segments[segments.command.map(any)]
    yaw = moving.yaw_rate_error_radps.abs().fillna(moving.command.str[2].abs())
    turns = moving.assign(steady_yaw_error_radps=yaw, commands=1).groupby(run)
    first = segments[segments.groupby(run).cumcount() == 1].set_index(run)  # 0 is the stand
    per_distance = ["energy_per_weight_m", "foot_slip_m"]
    episodes = episodes.assign(
        **{name: episodes[name].where(episodes.profile != "turn") for name in per_distance}
    )
    return (
        episodes.join(sums.speed_error_mps.sum().rename("steady_error_mps"), on=run)
        .join(sums.steady_command_mps.sum(), on=run)
        .join(turns[["steady_yaw_error_radps", "commands"]].sum(), on=run)
        .join(first.response_s.fillna(NO_RESPONSE), on=run)
    )


def tile_table(episodes: pd.DataFrame) -> pd.DataFrame:
    """Per tiles condition, tile and method: the episodes, the share that fell and the mean speed error.

    A tile is a rough sub-terrain, or a block's stiffness and friction.
    """
    tiles = episodes.assign(tile=episodes.groups.map(" ".join))
    return (
        tiles.groupby(["condition", "tile", "method"])
        .agg(
            episodes=("fell", "size"),
            falls=("fell", "mean"),
            speed_error_mps=("lin_vel_error_mps", "mean"),
        )
        .reset_index()
    )


def slab_table(episodes: pd.DataFrame, baseline: str | None) -> pd.DataFrame:
    """One row per slab condition, method and metric: the value and its 95% interval.

    With a `baseline` method, also the difference to it with an interval of its own.
    """
    rows, rng = [], np.random.default_rng(0)
    for key, cell in episodes.groupby(["condition", "family", "friction"]):
        condition, family, mu = cast(tuple[str, str, float], key)
        for metric, columns in SLAB.items():
            if family == "pushed" and columns[0] == "response_s":
                continue  # every run is pushed 1 s into its first command, inside the response's window
            values = {m: bootstrap(g, *columns, rng=rng) for m, g in cell.groupby("method")}
            for method, (value, draws) in values.items():
                row: dict[str, object] = {"condition": condition, "family": family, "friction": mu}
                row |= {"metric": metric, "method": method, "value": value}
                row["low"], row["high"] = bounds(draws)
                if baseline in values and method != baseline:
                    other, other_draws = values[baseline]
                    row["difference"] = value - other
                    row["difference_low"], row["difference_high"] = bounds(draws - other_draws)
                rows.append(row)
    return pd.DataFrame(rows)


def slab(table: pd.DataFrame, methods: Mapping[str, int], path: Path) -> None:
    """Every metric of `SLAB` against the slab's friction, a row of panels per family."""
    families = [f for f in SLAB_FAMILIES if (table.family == f).any()]
    size = (2.5 * len(SLAB) + 1, 2.7 * len(families))
    fig, axes = plt.subplots(
        len(families), len(SLAB), figsize=size, sharex=True, sharey="col", squeeze=False
    )
    for row, family in zip(axes, families, strict=True):
        for ax, metric in zip(row, SLAB, strict=True):
            panel = table[(table.family == family) & (table.metric == metric)]
            for k, method in enumerate(methods):
                line = panel[panel.method == method].sort_values("friction")
                ax.fill_between(
                    line.friction, line.low, line.high, color=COLORS[k], alpha=0.2, linewidth=0
                )
                ax.plot(
                    line.friction, line.value, "o-", color=COLORS[k], markersize=3.5, linewidth=1.5
                )
            if metric.startswith("falls"):
                ax.set_ylim(-0.03, 1.03)
            elif metric.startswith(("cost", "foot")):
                ax.set_yscale("log")
            ax.set_title(metric.replace(" [", "\n["), fontsize=8)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
        row[0].set_ylabel(SLAB_FAMILIES[family])
    fig.supxlabel("friction of the slab", color=MUTED, fontsize=9)
    legend(fig, methods)
    save(fig, path)


def curve(
    curves: pd.DataFrame, episodes: pd.DataFrame, methods: Mapping[str, int], path: Path
) -> None:
    """Speed error by distance into the long strips' pit (from x = 0), over the robots that got that far.

    A line ends where fewer than half of its robots are left: the rest are mostly the better ones.
    """
    data = curves[curves.family == "long"]
    counts = episodes[episodes.family == "long"].groupby(["ground", "method"]).size()
    grounds = sorted(data.ground.unique())
    fig, axes = plt.subplots(
        1, len(grounds), figsize=(2.4 * len(grounds) + 1, 2.8), sharey=True, squeeze=False
    )
    for ax, ground in zip(axes[0], grounds, strict=True):
        for k, method in enumerate(methods):
            cell = data[(data.ground == ground) & (data.method == method)]
            bins = cell.dropna(subset=["speed_error_mps"]).groupby("x_m").speed_error_mps
            line = bins.mean()[bins.count() >= counts.get((ground, method), 0) / 2]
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
def main(
    results: Path,
    *,
    robot: str = "AnymalD",
    baseline: str | None = None,
    show: list[str] | None = None,
) -> None:
    """Write the tables and figures of `robot`'s policies to `<results>/report-<robot>/`.

    Args:
        results: A version's results folder, e.g. `logs/benchmark/v3`.
        robot: The robot whose policies to show.
        baseline: A method; `slab.csv` then has every other one's difference to it.
        show: The methods in the figures (the tables have all), in the order of their colors.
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
    tiles = episodes[episodes.family == "tiles"]
    if len(tiles) and "groups" in tiles:
        tile_table(tiles).to_csv(out / "tiles.csv", index=False)
    slabs = episodes[episodes.family.isin(list(SLAB_FAMILIES))]
    if len(slabs):
        slabs = slab_table(add_segment_metrics(slabs, tables["segments"]), baseline)
        slabs.to_csv(out / "slab.csv", index=False)
    # each method's number of training seeds; its position here is its color in every figure
    methods = episodes.groupby("method").train_seed.nunique().to_dict()
    if show is not None:
        if unknown := sorted(set(show) - methods.keys()):
            raise SystemExit(f"no results for {unknown}: the methods are {sorted(methods)}")
        methods = {method: methods[method] for method in show}
    if len(methods) > len(COLORS):
        raise SystemExit(
            f"{len(methods)} methods, but colors for {len(COLORS)}: pick some by --show"
        )
    episodes = episodes[episodes.method.isin(list(methods))]
    plt.rcParams["figure.constrained_layout.use"] = True
    overview(episodes, methods, out / "success.png")
    others = episodes[~episodes.family.isin(list(SLAB_FAMILIES))]
    for name in ("fell", "lin_vel_error_mps", "yaw_rate_error_radps", "pits_cleared"):
        if name in others and others[name].notna().any():
            metric(episodes, name, methods, out / f"{name}.png")
    if len(slabs):
        selected_slabs = slabs[slabs.method.isin(list(methods))]
        if not selected_slabs.empty:
            slab(selected_slabs, methods, out / "slab.png")
    if "curve" in tables:
        curves = tables["curve"][tables["curve"].method.isin(list(methods))]
        if (curves.family == "long").any():
            curve(curves, episodes, methods, out / "curve.png")


if __name__ == "__main__":
    app()
