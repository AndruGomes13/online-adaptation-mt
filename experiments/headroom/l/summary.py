# /// script
# requires-python = ">=3.12"
# dependencies = ["cyclopts", "matplotlib", "pandas", "tabulate"]
# ///
"""Track L's tables from benchmark result files: one row per condition and policy, the benchmark's own metrics.

Run: `uv run experiments/headroom/l/summary.py logs/headroom_l/benchmark/v3 [--only 'l_snow*'] [--csv out.csv]`
"""

import sys
from fnmatch import fnmatch
from pathlib import Path

import cyclopts
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "benchmark"))
from plot import add_segment_metrics
from results import load

app = cyclopts.App(help=__doc__)


def ratio(rows: pd.DataFrame, top: str, bottom: str) -> float:
    if top not in rows or rows[bottom].sum() == 0:
        return float("nan")
    return rows[top].sum() / rows[bottom].sum()


def table(results: Path, only: str = "*") -> pd.DataFrame:
    tables = load(results)
    episodes, segments = pd.DataFrame(tables["episodes"]), pd.DataFrame(tables["segments"])
    if len(segments):
        episodes = add_segment_metrics(episodes, segments)
    rows = []
    keys = ["condition", "method", "train_seed", "eval_seed"]
    for key, cell in episodes.groupby(keys):
        if not fnmatch(str(key[1]), only):
            continue
        row = dict(zip(keys, key, strict=True)) | {
            "episodes": len(cell),
            "falls": cell.fell.mean(),
            "success": cell.success.mean(),
            # tracking tests: steady error over the commanded speed; elsewhere the mean error in m/s
            "speed_error": ratio(cell, "steady_error_mps", "steady_command_mps")
            if cell.get("steady_command_mps", pd.Series(dtype=float)).notna().any()
            else cell.lin_vel_error_mps.mean(),
            "cot": ratio(cell, "energy_per_weight_m", "distance_m"),
            "slip": ratio(cell, "foot_slip_m", "distance_m") if "foot_slip_m" in cell else None,
            "distance_m": cell.distance_m.sum() if "distance_m" in cell else None,
        }
        for field in ("arm", "tag", "iteration", "real_steps"):
            if field in cell:
                row[field] = cell[field].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


@app.default
def main(results: Path, *, only: str = "*", csv: Path | None = None) -> None:
    summary = table(results, only)
    if csv is not None:
        summary.to_csv(csv, index=False)
    for condition, rows in summary.groupby("condition"):
        print(f"\n### {condition}\n")  # noqa: T201  # CLI report
        columns = ["method", "train_seed", "eval_seed", "episodes", "falls", "success"]
        columns += ["speed_error", "cot", "slip", "distance_m"]
        print(rows[columns].to_markdown(index=False, floatfmt=".3f"))  # noqa: T201


if __name__ == "__main__":
    app()
