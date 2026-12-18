"""Workstream 2, step 1: the momentum observer against the injected force, from `scenarios.py` traces.

    python experiments/safe_eps/analyze_observer.py out.md run_dir [run_dir ...]

Per run (one noise setting each): RMSE and mean absolute error of |F_hat| against |F| (both as shares of max force,
x 200 N in the table), their correlation, the lag that maximizes the cross-correlation, and as a detector of "force
above budget b" (b = 0.25, 0.5, 0.75): the true and false positive rates of |F_hat| > b + 0.01 per trace sample.
Traces are every 5th control step (10 Hz) of two robots per (scenario, tuner); fake spikes of the false-alarm
scenario are left out.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

F_MAX = 200.0


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    lines = ["# Momentum observer against the injected force", ""]
    lines.append(
        "| run | samples | RMSE [N] | MAE [N] | corr | lag [s] | b=0.25 TPR/FPR | b=0.5 TPR/FPR | b=0.75 TPR/FPR |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for run_dir in map(Path, argv[1:]):
        text = (run_dir / "traces.csv").read_text().splitlines()
        noise = text[0].split("noise=")[1].split()[0] if text[0].startswith("#") else "?"
        rows = [
            r
            for r in csv.DictReader(line for line in text if not line.startswith("#"))
            if r["scenario"] != "false_alarm"
        ]
        series: dict[tuple[str, str, str], list[tuple[float, float, float]]] = defaultdict(list)
        for r in rows:
            series[(r["scenario"], r["tuner"], r["env"])].append(
                (float(r["t"]), float(r["force_true"]), float(r["force_obs"]))
            )
        true = np.array([v[1] for s in series.values() for v in s])
        obs = np.array([v[2] for s in series.values() for v in s])
        err = (obs - true) * F_MAX
        corr = float(np.corrcoef(true, obs)[0, 1]) if true.std() > 0 else float("nan")
        # lag: shift the observed series back by k samples (0.1 s each), best mean correlation
        best, best_k = -1.0, 0
        for k in range(6):
            cs = []
            for s in series.values():
                a = np.array([v[1] for v in s])
                b = np.array([v[2] for v in s])
                if len(a) > k + 10 and a.std() > 0:
                    x, y = a[: len(a) - k], b[k:]
                    if y.std() > 0:
                        cs.append(np.corrcoef(x, y)[0, 1])
            if cs and np.mean(cs) > best:
                best, best_k = float(np.mean(cs)), k
        det = []
        for budget in (0.25, 0.5, 0.75):
            pos, neg = true > budget, true <= budget
            flag = obs > budget + 0.01
            tpr = flag[pos].mean() if pos.any() else float("nan")
            fpr = flag[neg].mean() if neg.any() else float("nan")
            det.append(f"{tpr:.2f} / {fpr:.3f}")
        lines.append(
            f"| {run_dir.name} (noise {noise} N) | {len(true)} | {np.sqrt(np.mean(err**2)):.1f} | "
            f"{np.mean(np.abs(err)):.1f} | {corr:.3f} | {best_k * 0.1:.1f} | "
            + " | ".join(det)
            + " |"
        )
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))  # noqa: T201


if __name__ == "__main__":
    main(sys.argv[1:])
