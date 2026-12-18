"""The cost of eps without disturbance (`cost_eval.py` CSVs): power, COT, tracking and falls per policy and command.

    python experiments/safe_eps/analyze_cost.py out_dir flat=flat.csv heavy=heavy.csv rough=rough.csv soft=soft.csv

COT is pooled: total energy / (m g total distance) over a cell's robots (so a robot that barely moves does not blow up
its mean). Tracking counts a fallen robot's remaining time as the full command.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
ORANGE, TEXT, GRID = "#f47230", "#191919", "#e5e5e5"
FIXED = ["fix0", "fix025", "fix05", "fix075", "fix1"]


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for arg in argv[1:]:
        ground, path = arg.split("=", 1)
        rows = list(
            csv.DictReader(
                line for line in Path(path).read_text().splitlines() if not line.startswith("#")
            )
        )
        cells = defaultdict(list)
        for r in rows:
            cells[
                (r["policy"], float(r["eps"]), float(r["vx"]), float(r["vy"]), float(r["yaw_rate"]))
            ].append(r)
        for (policy, eps, vx, vy, wz), rs in sorted(cells.items()):
            energy = sum(float(r["power_w"]) * float(r["time_s"]) for r in rs)
            # m g from each robot's own COT: E / (COT D)
            mg = sum(
                float(r["power_w"])
                * float(r["time_s"])
                / (float(r["cot"]) * float(r["distance_m"]))
                for r in rs
            ) / len(rs)
            dist = sum(float(r["distance_m"]) for r in rs)
            table.append(
                {
                    "ground": ground, "policy": policy, "eps": eps, "command": f"{vx:g},{vy:g},{wz:g}", "n": len(rs),
                    "falls": sum(int(r["fell"]) for r in rs), "power_w": sum(float(r["power_w"]) for r in rs) / len(rs),
                    "cot": energy / (mg * max(dist, 1e-3)),
                    "track_err": sum(float(r["lin_err_full"]) for r in rs) / len(rs),
                    "yaw_err": sum(float(r["yaw_err"]) for r in rs) / len(rs),
                }
            )  # fmt: skip
    with (out / "cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    lines = [
        "# Cost of eps without disturbance",
        "",
        "| ground | command | policy | n | falls | power [W] | COT | track err |",
    ]
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in table:
        lines.append(
            f"| {r['ground']} | {r['command']} | {r['policy']} | {r['n']} | {r['falls']} | {r['power_w']:.0f} | "
            f"{r['cot']:.2f} | {r['track_err']:.3f} |"
        )
    (out / "cost.md").write_text("\n".join(lines) + "\n")
    # figure: COT and tracking against the forward speed on flat ground, the fixed family and the conditioned policy
    flat = [r for r in table if r["ground"] == "flat" and r["command"].endswith(",0,0")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, metric, label in (
        (axes[0], "cot", "cost of transport"),
        (axes[1], "track_err", "tracking error [m/s]"),
    ):
        ax.grid(True, color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for k, p in enumerate(FIXED):
            pts = sorted(
                (float(r["command"].split(",")[0]), r[metric]) for r in flat if r["policy"] == p
            )
            ax.plot(
                *zip(*pts, strict=True),
                color=BLUES[k],
                linewidth=2,
                marker="o",
                markersize=4,
                label=f"fixed ε = {[0, 0.25, 0.5, 0.75, 1][k]}",
            )
        for p, style in (("cond0", "--"), ("cond1", ":")):
            pts = sorted(
                (float(r["command"].split(",")[0]), r[metric]) for r in flat if r["policy"] == p
            )
            ax.plot(*zip(*pts, strict=True), color=ORANGE, linewidth=1.6, linestyle=style, marker="s", markersize=3,
                    label=f"conditioned, ε = {p[-1]}")  # fmt: skip
        ax.set_xlabel("commanded forward speed [m/s]", fontsize=8, color=TEXT)
        ax.set_ylabel(label, fontsize=8, color=TEXT)
        ax.tick_params(labelsize=7.5)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(
        "What a high ε costs with no disturbance (flat ground, PhysX)", fontsize=9, color=TEXT
    )
    fig.tight_layout()
    fig.savefig(out / "cost.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
