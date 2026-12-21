# /// script
# requires-python = ">=3.12"
# dependencies = ["cyclopts", "matplotlib", "pandas"]
# ///
"""The headroom table: per ground and metric, RMA over its seeds, privileged PPO, the specialist and the gap.

Run: `uv run experiments/headroom/k/table.py <results dir>... [--out docs/headroom/k-table.md]`

Each results dir is a `logs/benchmark/v3` of one host. A gap is the specialist (its seed mean) minus RMA's seed mean; it is marked
real when it is larger than the range of RMA's seeds (max minus min) and RMA has more than one seed.

RMA seed 42 and the `longer` control exist twice: trained on the old stack (Newton 1.6.1, `stack` in the manifest) and
retrained on this one. The retrained ones are `rma` and `longer`; the old ones get their own columns.
"""

import sys
from pathlib import Path

import cyclopts
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "benchmark"))
from plot import add_segment_metrics
from results import load

EVAL_SEEDS = (8201, 8202)
# metric: (numerator, denominator or None for a mean, digits, a larger value is better)
FALLS = ("falls [%]", "fell", None, 1, False)
COT = ("cost of transport", "energy_per_weight_m", "distance_m", 2, False)
SLIP = ("foot slip [m/m]", "foot_slip_m", "distance_m", 2, False)
STEADY = ("steady speed error [% of command]", "steady_error_mps", "steady_command_mps", 1, False)
METRICS = {
    "tiles": [FALLS, ("speed error [m/s]", "lin_vel_error_mps", None, 3, False), COT, SLIP],
    "friction": [FALLS, STEADY, COT, SLIP],
    "newton": [FALLS, STEADY, COT, SLIP],
    "tracking": [FALLS, STEADY, COT, SLIP],
    "paths": [
        FALLS,
        ("paths finished [%]", "success", None, 1, True),
        ("speed error [m/s]", "lin_vel_error_mps", None, 3, False),
        COT,
    ],
    "arena": [FALLS, ("distance walked [m per episode]", "distance_m", None, 2, True), COT],
}
PERCENT = {"fell", "success", "steady_error_mps"}
# condition -> the methods that are its specialists, the first found is used
SPECIALISTS = {
    "snow": ["spec_snow", "spec_snow_old"],
    "mud": ["spec_mud", "spec_mud_old"],
    "ice": ["spec_ice", "spec_ice_fixed_old", "spec_ice_old"],
    "friction_0.8": ["spec_slab_0.8", "spec_dry_old"],
    "friction_0.3": ["spec_slab_0.3"],
    "newton_0.3": ["spec_slab_0.3"],
    "friction_0.1": ["spec_ice", "spec_ice_fixed_old", "spec_ice_old"],
}
CONDITIONS = [
    "tiles_physx",
    "tiles_newton",
    "friction_0.8",
    "friction_0.3",
    "friction_0.1",
    "newton_0.3",  # the slab 0.3 specialist's own simulator
    *(
        f"{family}_{ground}"
        for ground in ("snow", "mud", "ice")
        for family in ("paths", "tracking", "arena")
    ),
]
# trained on the old stack and since retrained: method -> its label here
OLD = {"rma": "rma_old", "longer": "longer_old"}
CROSS = ["rma", "start_ppo", "spec_snow", "spec_mud", "spec_ice", "spec_slab_0.8", "spec_slab_0.3"]
CROSS_CONDITIONS = [
    "tiles_physx",
    "tiles_newton",
    *(
        f"{family}_{ground}"
        for ground in ("snow", "mud")
        for family in ("paths", "tracking", "arena")
    ),
    "friction_0.8",
    "friction_0.3",
    "friction_0.1",
]
app = cyclopts.App(help=__doc__)


def value(rows: pd.DataFrame, top: str, bottom: str | None) -> float:
    """Sum over sum, or the mean; percent for shares. Sums, so that a robot that barely moved does not get its own COT."""
    if rows.empty or top not in rows or rows[top].isna().all():
        return float("nan")
    result = rows[top].sum() / rows[bottom].sum() if bottom else rows[top].astype(float).mean()
    return float(result) * (100.0 if top in PERCENT else 1.0)


def seed_values(cell: pd.DataFrame, method: str, top: str, bottom: str | None) -> list[float]:
    """The metric of each training seed of `method`."""
    return [value(g, top, bottom) for _, g in cell[cell.method == method].groupby("train_seed")]


def spread(values: list[float], digits: int) -> str:
    """Mean [min, max] (seeds)."""
    if not values:
        return "–"
    mean = sum(values) / len(values)
    if len(values) == 1:
        return f"{mean:.{digits}f} (1)"
    return f"{mean:.{digits}f} [{min(values):.{digits}f}, {max(values):.{digits}f}] ({len(values)})"


def specialists_of(condition: str, methods: set[str]) -> list[str]:
    key = condition if condition in SPECIALISTS else condition.split("_")[-1]
    return [m for m in SPECIALISTS.get(key, []) if m in methods]


def relabel(rows: pd.DataFrame) -> pd.DataFrame:
    """The old-stack runs of the retrained methods under their `OLD` label."""
    old = rows.method.isin(OLD) & (rows["stack"] == "newton-1.6.1")
    return rows.assign(method=rows.method.where(~old, rows.method.map(OLD)))


@app.default
def main(results: list[Path], *, out: Path | None = None) -> None:
    """Write the table as Markdown.

    Args:
        results: `logs/benchmark/v<N>` directories.
        out: File to write; standard output by default.
    """
    tables: dict[str, list] = {"episodes": [], "segments": []}
    for path in results:
        loaded = load(path)
        tables["episodes"] += loaded["episodes"]
        tables["segments"] += loaded["segments"]
    episodes, segments = pd.DataFrame(tables["episodes"]), pd.DataFrame(tables["segments"])
    episodes = episodes[episodes.eval_seed.isin(EVAL_SEEDS)]
    segments = relabel(segments) if not segments.empty else segments
    episodes = relabel(episodes)
    if not segments.empty:
        segments = segments[segments.eval_seed.isin(EVAL_SEEDS)]
    if not segments.empty:
        episodes = add_segment_metrics(episodes, segments)
    lines = [
        "| Condition | Metric | RMA: mean [min, max] (seeds) | RMA seed 42 of the old stack "
        "| Privileged PPO: mean [min, max] (seeds) | Start PPO | Same PPO, 1500 more iterations "
        "| The same on the old stack | Specialist | Gap: specialist − RMA | Real? |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for condition in CONDITIONS:
        cell = episodes[episodes.condition == condition]
        if cell.empty:
            continue
        family = cell.family.iloc[0]
        methods = set(cell.method)
        for label, top, bottom, digits, more_is_better in METRICS[family]:

            def seeds(
                method: str, cell: pd.DataFrame = cell, top: str = top, bottom: str | None = bottom
            ) -> list[float]:
                return seed_values(cell, method, top, bottom)

            def show(values: list[float], digits: int = digits) -> str:
                return spread(values, digits)

            rma = seeds("rma")
            row = [condition, label, show(rma), show(seeds("rma_old")).removesuffix(" (1)")]
            row += [show(seeds("priv_ppo"))]
            row += [
                show(seeds(method)).removesuffix(" (1)")
                for method in ("start_ppo", "longer", "longer_old")
            ]
            names = specialists_of(condition, methods)
            if names and rma:
                found = seeds(names[0])
                spec = sum(found) / len(found)
                mean, seed_range = sum(rma) / len(rma), max(rma) - min(rma)
                gap = spec - mean
                better = gap > 0 if more_is_better else gap < 0
                if len(rma) < 2:
                    real = "one RMA seed"
                elif abs(gap) > seed_range:
                    real = "yes, specialist better" if better else "yes, RMA better"
                else:
                    real = "no"
                old = " (old stack)" if names[0].endswith("_old") else ""
                row += [f"{show(found).removesuffix(' (1)')}{old}", f"{gap:+.{digits}f}", real]
            else:
                row += ["–", "–", "–"]
            lines.append("| " + " | ".join(row) + " |")
    # the specialists away from their ground: what they forget on the tiles, and the slab's on snow and mud
    lines += [
        "",
        "| Condition | Metric | " + " | ".join(CROSS) + " |",
        "|---|---|" + "---|" * len(CROSS),
    ]
    for condition in CROSS_CONDITIONS:
        cell = episodes[episodes.condition == condition]
        if cell.empty:
            continue
        for label, top, bottom, digits, _ in METRICS[cell.family.iloc[0]]:
            row = [condition, label]
            for method in CROSS:
                found = seed_values(cell, method, top, bottom)
                row.append(f"{sum(found) / len(found):.{digits}f}" if found else "–")
            lines.append("| " + " | ".join(row) + " |")
    text = "\n".join(lines) + "\n"
    if out:
        out.write_text(text)
    else:
        print(text)  # noqa: T201


if __name__ == "__main__":
    app()
