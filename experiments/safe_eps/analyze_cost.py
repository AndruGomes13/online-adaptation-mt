"""The cost of eps without disturbance (`cost_eval.py` CSVs), and its trade-off against falls.

    python experiments/safe_eps/analyze_cost.py out_dir flat=flat.csv heavy=heavy.csv ... \
        [--sweep flat=sweep/flat.csv --sweep rough=sweep/rough.csv] [--speed 1.0]

Per (ground, policy, eps, command): falls, power, tracking (a fallen robot's remaining time counts
as the full command) and the cost of transport, pooled: total energy / (m g total distance) over
the cell's robots, so a robot that barely moves does not blow up the mean. With `--sweep`
(`sweep.py` CSVs), `pareto_<speed>.png`: per sweep ground, the fall rate at push levels 1.0 and up
against the COT on flat ground at `--speed` m/s, one point per eps, for the fixed family (policies
`fix*`) and the conditioned policy (`cond*`).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from common import is_conditioned, read_csv, write_csv

BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # ordinal eps 0 .. 1
BLUE, ORANGE, TEXT, GRID = "#1b64be", "#f47230", "#191919", "#e5e5e5"


@dataclass
class Cost:
    ground: str
    policy: str
    eps: float
    command: str  # vx,vy,yaw_rate
    n: int
    falls: int
    power_w: float
    energy_j: float  # all the cell's robots
    work_j: float  # m g distance, all the cell's robots
    cot: float
    track_err: float
    yaw_err: float


def mean(rows: list[dict[str, str]], key: str) -> float:
    return sum(float(r[key]) for r in rows) / len(rows)


def family(policy: str) -> str:
    return "conditioned" if is_conditioned(policy) else "fixed"


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    inputs, sweeps, speed = [], [], 1.0
    args = iter(argv[1:])
    for a in args:
        if a == "--sweep":
            sweeps.append(next(args).split("=", 1))
        elif a == "--speed":
            speed = float(next(args))
        else:
            inputs.append(a.split("=", 1))
    costs: list[Cost] = []
    for ground, path in inputs:
        cells: dict[tuple[str, float, str], list[dict[str, str]]] = defaultdict(list)
        for r in read_csv(path):
            command = ",".join(f"{float(r[k]):g}" for k in ("vx", "vy", "yaw_rate"))
            cells[(r["policy"], float(r["eps"]), command)].append(r)
        for (policy, eps, command), rs in sorted(cells.items()):
            energy = sum(float(r["energy_j"]) for r in rs)
            work = sum(float(r["mass_kg"]) * 9.81 * float(r["distance_m"]) for r in rs)
            costs.append(
                Cost(
                    ground,
                    policy,
                    eps,
                    command,
                    len(rs),
                    sum(int(r["fell"]) for r in rs),
                    mean(rs, "power_w"),
                    energy,
                    work,
                    energy / max(work, 1e-9),
                    mean(rs, "lin_err_full"),
                    mean(rs, "yaw_err"),
                )  # fmt: skip
            )
    write_csv(out / "cost.csv", [asdict(c) for c in costs])
    lines = [
        "# Cost of eps without disturbance",
        "",
        "| ground | command | policy | n | falls | power [W] | COT | track err |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {c.ground} | {c.command} | {c.policy} | {c.n} | {c.falls} | {c.power_w:.0f} | "
        f"{c.cot:.2f} | {c.track_err:.3f} |"
        for c in costs
    ]
    (out / "cost.md").write_text("\n".join(lines) + "\n")
    flat = [c for c in costs if c.ground == "flat" and c.command.endswith(",0,0")]
    plot_cost(out / "cost.png", flat)
    if sweeps:
        plot_pareto(out, flat, sweeps, speed)


def style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7.5)


def plot_cost(path: Path, flat: list[Cost]) -> None:
    """COT and tracking against the forward speed on flat ground, per policy."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    policies = sorted({(family(c.policy), c.eps, c.policy) for c in flat}, reverse=True)
    for ax, metric, label in (
        (axes[0], "cot", "cost of transport"),
        (axes[1], "track_err", "tracking error [m/s]"),
    ):
        style(ax)
        for fam, eps, policy in policies:
            pts = sorted(
                (float(c.command.split(",")[0]), getattr(c, metric))
                for c in flat
                if c.policy == policy
            )
            xs, ys = zip(*pts, strict=True)
            if fam == "conditioned":
                ax.plot(xs, ys, color=ORANGE, linewidth=1.6, linestyle="--", marker="s",
                        markersize=3, label=f"conditioned, ε = {eps:g}")  # fmt: skip
            else:
                ax.plot(xs, ys, color=BLUES[min(round(eps * 4), 4)], linewidth=2, marker="o",
                        markersize=4, label=f"fixed ε = {eps:g}")  # fmt: skip
        ax.set_xlabel("commanded forward speed [m/s]", fontsize=8, color=TEXT)
        ax.set_ylabel(label, fontsize=8, color=TEXT)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("What a high ε costs with no disturbance (flat ground)", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pareto(out: Path, flat: list[Cost], sweeps: list[list[str]], speed: float) -> None:
    command = f"{speed:g},0,0"
    energy: dict[tuple[str, float], float] = defaultdict(float)
    work: dict[tuple[str, float], float] = defaultdict(float)
    for c in flat:
        if c.command == command:  # pooled over the policies (seeds) of one family and eps
            energy[(family(c.policy), c.eps)] += c.energy_j
            work[(family(c.policy), c.eps)] += c.work_j
    cot = {k: energy[k] / max(work[k], 1e-9) for k in energy}
    rows: list[dict[str, object]] = []
    fig, axes = plt.subplots(1, len(sweeps), figsize=(4.2 * len(sweeps), 3.6), squeeze=False)
    for ax, (ground, path) in zip(axes[0], sweeps, strict=True):
        falls: dict[tuple[str, float], list[int]] = defaultdict(list)
        for r in read_csv(path):
            if float(r["level"]) >= 1.0:
                falls[(family(r["policy"]), float(r["eps"]))].append(int(r["fell"]))
        for fam, color, marker in (("fixed", BLUE, "o"), ("conditioned", ORANGE, "s")):
            pts = sorted(
                (k[1], sum(v) / len(v), cot[k])
                for k, v in falls.items()
                if k[0] == fam and k in cot
            )
            rows += [
                {"ground": ground, "family": fam, "eps": e, "fall_rate": x, "cot": y}
                for e, x, y in pts
            ]
            if not pts:
                continue
            _, xs, ys = zip(*pts, strict=True)
            ax.plot(xs, ys, color=color, linewidth=1.8, marker=marker, markersize=6, label=fam)
            for e, x, y in pts:
                if fam == "fixed" or e in (0.0, 1.0):  # the conditioned points cluster: ends only
                    ax.annotate(f"ε={e:g}", (x, y), textcoords="offset points", xytext=(5, 3),
                                fontsize=7)  # fmt: skip
        style(ax)
        ax.set_xlabel(f"fall rate, push level 1.0 and up ({ground})", fontsize=8, color=TEXT)
        ax.set_ylabel(f"cost of transport at {speed:g} m/s, no pushes", fontsize=8, color=TEXT)
        ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle("Energy without disturbance against falls under pushes, per ε", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"pareto_{speed:g}.png", dpi=150)
    plt.close(fig)
    write_csv(out / f"pareto_{speed:g}.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1:])
