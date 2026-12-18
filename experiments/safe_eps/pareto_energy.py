"""Workstream 1's Pareto front with the real cost: energy without disturbance against falls under pushes, per eps.

    python experiments/safe_eps/pareto_energy.py out_dir --cost flat.csv --cost flat_cond_mid.csv \
        --sweep flat=sweep_all/flat.csv --sweep rough=sweep_all/rough.csv [--speed 1.0]

x: the fall rate at push levels 1.0 and 1.25 (`sweep.py` CSVs, one panel per ground). y: the cost of transport at
`--speed` m/s with no pushes (`cost_eval.py` CSVs, pooled energy / (m g distance)). One point per eps, for the fixed
family (policies `fix*`) and the conditioned policy (`cond*` in the cost CSVs, `cond` in the sweeps).
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, TEXT, GRID = "#1b64be", "#f47230", "#191919", "#e5e5e5"


def read(path: str) -> list[dict[str, str]]:
    return list(
        csv.DictReader(
            line for line in Path(path).read_text().splitlines() if not line.startswith("#")
        )
    )


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    costs, sweeps, speed = [], [], 1.0
    args = iter(argv[1:])
    for a in args:
        if a == "--cost":
            costs.append(next(args))
        elif a == "--sweep":
            sweeps.append(next(args).split("=", 1))
        elif a == "--speed":
            speed = float(next(args))
    # COT per (family, eps) at the speed, straight ahead
    energy, weight_dist = defaultdict(float), defaultdict(float)
    for path in costs:
        for r in read(path):
            if abs(float(r["vx"]) - speed) > 1e-6 or float(r["vy"]) or float(r["yaw_rate"]):
                continue
            family = "fixed" if r["policy"].startswith("fix") else "conditioned"
            key = (family, float(r["eps"]))
            e = float(r["power_w"]) * float(r["time_s"])
            energy[key] += e
            weight_dist[key] += e / float(r["cot"])  # m g distance
    cot = {k: energy[k] / weight_dist[k] for k in energy}
    rows = []
    fig, axes = plt.subplots(1, len(sweeps), figsize=(4.2 * len(sweeps), 3.6), squeeze=False)
    for ax, (ground, path) in zip(axes[0], sweeps, strict=True):
        falls, count = defaultdict(int), defaultdict(int)
        for r in read(path):
            if float(r["level"]) < 1.0:
                continue
            family = "conditioned" if r["policy"] == "cond" else "fixed"
            key = (family, float(r["eps"]))
            falls[key] += int(r["fell"])
            count[key] += 1
        for family, color, marker in (("fixed", BLUE, "o"), ("conditioned", ORANGE, "s")):
            pts = sorted(
                (falls[k] / count[k], cot[k], k[1]) for k in count if k[0] == family and k in cot
            )
            for x, y, e in pts:
                rows.append(
                    {
                        "ground": ground,
                        "family": family,
                        "eps": e,
                        "fall_rate_hard": x,
                        f"cot_{speed:g}": y,
                    }
                )
            if not pts:
                continue
            xs, ys, es = zip(*sorted(pts, key=lambda p: p[2]), strict=True)
            ax.plot(xs, ys, color=color, linewidth=1.8, marker=marker, markersize=6, label=family)
            for x, y, e in zip(xs, ys, es, strict=True):
                if family == "conditioned" and e not in (0.0, 1.0):
                    continue  # its points cluster: label the ends only
                ax.annotate(
                    f"ε={e:g}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(5, 3),
                    fontsize=7,
                    color=TEXT,
                )
        ax.grid(True, color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel(f"fall rate, push level 1.0–1.25 ({ground})", fontsize=8, color=TEXT)
        ax.set_ylabel(f"cost of transport at {speed:g} m/s, no pushes", fontsize=8, color=TEXT)
        ax.tick_params(labelsize=7.5)
        ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle(
        "Pareto front: energy without disturbance against falls under pushes, per ε",
        fontsize=9,
        color=TEXT,
    )
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"pareto_energy_{speed:g}.png", dpi=150)
    plt.close(fig)
    with (out / f"pareto_energy_{speed:g}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)  # noqa: T201


if __name__ == "__main__":
    main(sys.argv[1:])
