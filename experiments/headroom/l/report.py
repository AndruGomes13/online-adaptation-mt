# /// script
# requires-python = ">=3.12"
# dependencies = ["cyclopts", "matplotlib", "pandas", "tabulate"]
# ///
"""Track L's result tables: each arm against the start controller and K's specialist, as a share of the gap closed.

Run: `uv run experiments/headroom/l/report.py <L results>/v3 <K results>/v3 [--seeds 8201 8202] > table.md`
     `uv run experiments/headroom/l/report.py curve <L dev results>/v3 > curve.md`   (each arm against real steps)

A cell is the mean over eval seeds and learner seeds, with the learner seeds' range when there are several; the share
of the gap closed is (start - arm) / (start - specialist), start and specialist on the same eval seeds.
"""

import sys
from pathlib import Path

import cyclopts
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from summary import table

app = cyclopts.App(help=__doc__)
# ground: (condition, column, label, scale, whether K's table calls the gap to the specialist real)
METRICS = {
    "snow": [
        ("tracking_snow", "speed_error", "steady speed error [%]", 100, True),
        ("tracking_snow", "cot", "cost of transport, tracking", 1, True),
        ("paths_snow", "cot", "cost of transport, paths", 1, True),
        ("paths_snow", "success", "paths finished [%]", 100, False),
        ("paths_snow", "falls", "falls on paths [%]", 100, True),
    ],
    "mud": [
        ("tracking_mud", "speed_error", "steady speed error [%]", 100, True),
        ("tracking_mud", "cot", "cost of transport, tracking", 1, True),
        ("paths_mud", "cot", "cost of transport, paths", 1, True),
        ("paths_mud", "success", "paths finished [%]", 100, True),
        ("paths_mud", "falls", "falls on paths [%]", 100, False),
    ],
    "slab": [
        ("friction_0.8", "speed_error", "steady speed error [%]", 100, True),
        ("friction_0.8", "cot", "cost of transport", 1, True),
    ],
    "ice": [
        ("arena_ice", "falls", "falls in the arena [%]", 100, True),
        ("paths_ice", "success", "paths finished [%]", 100, False),
        ("tracking_ice", "speed_error", "steady speed error [%]", 100, False),
    ],
}
SPECIALIST = {"snow": "spec_snow", "mud": "spec_mud", "slab": "spec_slab_0.8", "ice": "spec_ice"}
FORGOT = [
    ("tiles_physx", "falls", "rough tiles: falls [%]", 100, False),
    ("tiles_physx", "speed_error", "rough tiles: speed error [m/s]", 1, False),
]


def cell(rows: pd.DataFrame, column: str, scale: float) -> tuple[float, str]:
    """Mean over everything, and its text with the range over learner seeds."""
    per_seed = rows.groupby("train_seed")[column].mean() * scale
    mean = per_seed.mean()
    digits = 1 if scale == 100 else (3 if mean < 0.3 else 2)
    text = f"{mean:.{digits}f}"
    if len(per_seed) > 1:
        text += f" [{per_seed.min():.{digits}f}, {per_seed.max():.{digits}f}]"
    return mean, text


@app.default
def main(ours: Path, theirs: Path, *, seeds: tuple[int, ...] = (8201, 8202)) -> None:
    results = pd.concat([table(ours), table(theirs)])
    results = results[results.eval_seed.isin(seeds)].reset_index(drop=True)
    for ground, metrics in METRICS.items():
        arms = {
            "start (frozen RMA)": results.method == "l_start",
            "specialist (K)": (results.method == SPECIALIST[ground]) & (results.train_seed == 42),
        }
        prefix = f"l_{ground}_"
        names = sorted(m for m in results.method.unique() if m.startswith(prefix))
        last = {}
        for name in names:  # the last checkpoint of each arm and budget
            arm, _, at = name.removeprefix(prefix).rpartition("_")
            number = int(at.removeprefix("it").removeprefix("gen"))
            if arm not in last or number > last[arm][0]:
                last[arm] = (number, name)
        arms |= {arm: results.method == name for arm, (_, name) in sorted(last.items())}
        print(f"\n### {ground}\n")  # noqa: T201  # CLI report
        lines = []
        for condition, column, label, scale, real in [*metrics, *FORGOT]:
            here = results[results.condition == condition]
            values = {
                arm: cell(here[mask.loc[here.index]], column, scale)
                for arm, mask in arms.items()
                if mask.loc[here.index].any()
            }
            if "start (frozen RMA)" not in values:
                continue
            start = values["start (frozen RMA)"][0]
            spec = values.get("specialist (K)", (None, ""))[0]
            row = {"metric": label}
            for arm, (mean, text) in values.items():
                closed = ""
                if (
                    real
                    and spec is not None
                    and arm not in ("start (frozen RMA)", "specialist (K)")
                    and spec != start
                ):
                    closed = f" ({100 * (start - mean) / (start - spec):+.0f}%)"
                row[arm] = text + closed
            lines.append(row)
        print(pd.DataFrame(lines).fillna("–").to_markdown(index=False, disable_numparse=True))  # noqa: T201


# real steps: 19,584 / 57,984 / 192,000 for PPO, 24,000 / 64,000 / 192,000 for the search
STEPS = {"it50": "20k", "it150": "60k", "it499": "192k", "gen3": "20k", "gen8": "60k", "gen24": "192k"}


@app.command
def curve(ours: Path, *, recipe: str = "v2", learner: int = 8401) -> None:
    """Each arm at its three budgets, one learner seed, on the eval seed the ground was screened on.

    `--recipe ""` gives the first recipe, whose runs carry no tag.
    """
    results = table(ours)
    for ground, metrics in METRICS.items():
        seed = 8201 if ground == "mud" else 8101
        here = results[results.eval_seed == seed]
        print(f"\n### {ground} (eval seed {seed})\n")  # noqa: T201  # CLI report
        lines = []
        for condition, column, label, scale, _ in [*metrics, FORGOT[0]]:
            rows = here[here.condition == condition]
            start = rows[rows.method == "l_start"]
            if start.empty:
                continue
            for arm in ("latent_offset", "latent_affine", "action_bias", "adaptation_module", "full_actor", "search"):
                row = {"metric": label, "arm": arm, "start": cell(start, column, scale)[1]}
                for at, steps in STEPS.items():
                    name = "_".join(part for part in ("l", ground, arm, "" if arm == "search" else recipe, at) if part)
                    one = rows[(rows.method == name) & (rows.train_seed == learner)]
                    if len(one):
                        row[steps] = cell(one, column, scale)[1]
                if len(row) > 3:
                    lines.append(row)
        print(pd.DataFrame(lines).fillna("–").to_markdown(index=False, disable_numparse=True))  # noqa: T201


if __name__ == "__main__":
    app()
