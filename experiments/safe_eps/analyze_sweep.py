"""The eps sweep's analysis (`sweep.py` CSVs): a table per cell, whether falls are ordered by eps.

    python experiments/safe_eps/analyze_sweep.py out_dir flat=flat.csv rough=rough.csv ...

Per (ground, policy, eps, level): episodes, fall rate (Wilson 95%), tracking error counting fallen
time as the full commanded speed, CVaR10 of return, 10% quantile of the episode's minimum margin,
observer error.

Ordering, per ground and family (the conditioned policies, labelled `cond*`, over the eps they
read; the fixed family over its training eps; on rough ground also per terrain type):
- Spearman: rank correlation of eps with the fall rate pooled over levels (-1: perfectly ordered).
  For the family the unit of replication is the training run, so this is its evidence (a perfect
  rank of five by chance: p = 1/120).
- Trend: stratified Cochran-Armitage test of falls against eps (strata = levels), z < 0 when falls
  drop as eps grows; slope = the change of the fall rate from eps 0 to 1; "hard" = levels 0.75 and
  up. Per episode, so for the family it overstates the evidence.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import is_conditioned, read_csv, write_csv

BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # ordinal eps 0 .. 1
ORANGE, TEXT, GRID = "#f47230", "#191919", "#e5e5e5"


class Episode(NamedTuple):
    policy: str
    eps: float
    level: float
    terrain: str
    fell: int
    length_s: float
    ret: float
    lin_err: float
    cmd_speed: float
    min_margin: float
    force_err_n: float


@dataclass
class Cell:
    ground: str
    policy: str
    eps: float
    level: float
    n: int
    falls: int
    fall_rate: float
    fall_lo: float
    fall_hi: float
    track_err: float
    cvar10_return: float
    margin_q10: float
    force_err_n: float


@dataclass
class Ordering:
    ground: str
    family: str
    terrain: str
    fall_rate_by_eps: str
    spearman: float
    trend_z: float
    trend_p: float
    trend_slope: float
    hard_z: float
    hard_slope: float


def read(path: Path) -> list[Episode]:
    return [
        Episode(
            r["policy"],
            float(r["eps"]),
            float(r["level"]),
            r["terrain"],
            int(r["fell"]),
            float(r["length_s"]),
            float(r["return"]),
            float(r["lin_err"]),
            float(r["cmd_speed"]),
            float(r["min_margin"]),
            float(r["mean_force_err_n"]),
        )  # fmt: skip
        for r in read_csv(path)
    ]


def wilson(k: int, n: int) -> tuple[float, float]:
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def cvar(values: list[float], q: float = 0.1) -> float:
    v = np.sort(np.asarray(values))
    return float(v[: max(1, math.ceil(q * len(v)))].mean())


def cell(ground: str, rows: list[Episode], horizon: float) -> Cell:
    falls = sum(r.fell for r in rows)
    # tracking error over the whole horizon: after a fall, the full commanded speed
    full = [(r.lin_err * r.length_s + r.cmd_speed * (horizon - r.length_s)) / horizon for r in rows]
    return Cell(
        ground, rows[0].policy, rows[0].eps, rows[0].level, len(rows), falls, falls / len(rows),
        *wilson(falls, len(rows)), float(np.mean(full)), cvar([r.ret for r in rows]),
        float(np.quantile([r.min_margin for r in rows], 0.1)),
        float(np.nanmean([r.force_err_n for r in rows])),
    )  # fmt: skip


def ranks(x: list[float]) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    r = np.empty(len(a))
    r[a.argsort()] = np.arange(len(a))
    for v in np.unique(a):  # ties share their mean rank
        r[a == v] = r[a == v].mean()
    return r


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = ranks(x), ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() and ry.std() else math.nan


def trend(strata: list[list[Episode]]) -> tuple[float, float, float]:
    """Cochran-Armitage over strata: z, two-sided p, and the stratum-weighted least-squares slope."""
    num = var = sxy = sxx = 0.0
    for g in strata:
        if len(g) < 2:
            continue
        x = np.array([r.eps for r in g])
        y = np.array([r.fell for r in g], dtype=float)
        p, xc = y.mean(), x - x.mean()
        num += float((xc * y).sum())
        var += float(p * (1 - p) * (xc**2).sum())
        sxy += float((xc * (y - p)).sum())
        sxx += float((xc**2).sum())
    z = num / math.sqrt(var) if var > 0 else 0.0
    return z, math.erfc(abs(z) / math.sqrt(2)), sxy / sxx if sxx else 0.0


def ordering(ground: str, family: str, terrain: str, rows: list[Episode]) -> Ordering:
    by_level: dict[float, list[Episode]] = defaultdict(list)
    by_eps: dict[float, list[int]] = defaultdict(list)
    for r in rows:
        by_level[r.level].append(r)
        by_eps[r.eps].append(r.fell)
    eps = sorted(by_eps)
    rates = [float(np.mean(by_eps[e])) for e in eps]
    z, p, slope = trend(list(by_level.values()))
    hard_z, _, hard_slope = trend([g for level, g in by_level.items() if level >= 0.75])
    by_eps_text = " / ".join(f"{x:.2f}" for x in rates)
    return Ordering(
        ground, family, terrain, by_eps_text, spearman(eps, rates), z, p, slope, hard_z, hard_slope
    )


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    inputs = [(name, Path(path)) for name, path in (a.split("=", 1) for a in argv[1:])]
    cells: list[Cell] = []
    orders: list[Ordering] = []
    for ground, path in inputs:
        rows = read(path)
        horizon = max(r.length_s for r in rows)
        groups: dict[tuple[str, float, float], list[Episode]] = defaultdict(list)
        for r in rows:
            groups[(r.policy, r.eps, r.level)].append(r)
        cells += [cell(ground, rs, horizon) for _, rs in sorted(groups.items())]
        terrains = sorted({r.terrain for r in rows} - {"-"})
        for family in ("conditioned", "fixed"):
            mine = [r for r in rows if is_conditioned(r.policy) == (family == "conditioned")]
            for terrain in ["all", *(terrains if len(terrains) > 1 else [])]:
                sub = [r for r in mine if terrain in ("all", r.terrain)]
                if len({r.eps for r in sub}) > 1:
                    orders.append(ordering(ground, family, terrain, sub))
    write_csv(out / "summary.csv", [asdict(c) for c in cells])
    write_csv(out / "ordering.csv", [asdict(o) for o in orders])
    plot_falls(out / "falls_by_level.png", [g for g, _ in inputs], cells)
    plot_trend(out / "trend.png", orders)
    report(out / "summary.md", cells, orders)


def style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def plot_falls(path: Path, grounds: list[str], cells: list[Cell]) -> None:
    """Fall rate against the true level, one line per eps: the conditioned policy above the family."""
    cols = min(5, len(grounds))
    blocks = math.ceil(len(grounds) / cols)
    fig, axes = plt.subplots(
        2 * blocks, cols, figsize=(3.0 * cols, 5.0 * blocks), sharey=True, squeeze=False
    )
    for ax in axes.flat:
        ax.set_visible(False)
    for j, ground in enumerate(grounds):
        for i, name in enumerate(("ε-conditioned", "fixed-ε policies")):
            ax = axes[2 * (j // cols) + i, j % cols]
            ax.set_visible(True)
            style(ax)
            mine = [c for c in cells if c.ground == ground and is_conditioned(c.policy) == (i == 0)]
            for e in sorted({c.eps for c in mine}):
                pts = sorted((c.level, c.fall_rate) for c in mine if c.eps == e)
                ax.plot(*zip(*pts, strict=True), color=BLUES[min(round(e * 4), 4)], linewidth=2,
                        marker="o", markersize=3.5, label=f"ε = {e:g}")  # fmt: skip
            ax.set_title(f"{ground}: {name}", fontsize=8.5, color=TEXT)
            if i == 1:
                ax.set_xlabel("true push level (× 200 N)", fontsize=7.5, color=TEXT)
            if j % cols == 0:
                ax.set_ylabel("fall rate", fontsize=7.5, color=TEXT)
            ax.set_ylim(-0.02, 1.02)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trend(path: Path, orders: list[Ordering]) -> None:
    """Per ground, the fall-rate change from eps 0 to 1 (Cochran-Armitage slope)."""
    rows = [o for o in orders if o.terrain == "all"]
    grounds = list(dict.fromkeys(o.ground for o in rows))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    style(ax)
    width = 0.38
    for k, (family, color, label) in enumerate(
        (("conditioned", BLUES[3], "ε-conditioned"), ("fixed", ORANGE, "fixed-ε"))
    ):
        slope = {o.ground: o.trend_slope for o in rows if o.family == family}
        xs = [i + (k - 0.5) * width for i in range(len(grounds))]
        heights = [slope.get(g, 0.0) for g in grounds]
        ax.bar(xs, heights, width=width - 0.04, color=color, label=label)
    ax.axhline(0, color=TEXT, linewidth=0.8)
    ax.set_xticks(range(len(grounds)), grounds, rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("Δ fall rate, ε 0 → 1", fontsize=8, color=TEXT)
    ax.set_title("Larger ε, fewer falls? (below 0 = yes; all levels pooled)", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(path: Path, cells: list[Cell], orders: list[Ordering]) -> None:
    lines = [
        "# Sweep summary",
        "",
        "## Are falls ordered by eps?",
        "",
        "| ground | family | terrain | fall rate by eps | Spearman | trend z | trend p | slope "
        "| hard z | hard slope |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {o.ground} | {o.family} | {o.terrain} | {o.fall_rate_by_eps} | {o.spearman:.2f} | "
        f"{o.trend_z:.2f} | {o.trend_p:.3f} | {o.trend_slope:+.3f} | {o.hard_z:.2f} | "
        f"{o.hard_slope:+.3f} |"
        for o in orders
    ]
    lines += [
        "",
        "## Cells",
        "",
        "| ground | policy | eps | level | n | falls [95% CI] | track err (full) | CVaR10 return "
        "| margin q10 | obs err [N] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {c.ground} | {c.policy} | {c.eps:g} | {c.level:g} | {c.n} | "
        f"{c.fall_rate:.2f} [{c.fall_lo:.2f}, {c.fall_hi:.2f}] | {c.track_err:.3f} | "
        f"{c.cvar10_return:.2f} | {c.margin_q10:.2f} | {c.force_err_n:.1f} |"
        for c in cells
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
