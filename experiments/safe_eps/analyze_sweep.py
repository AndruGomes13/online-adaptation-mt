"""Workstream 1's analysis of `sweep.py` CSVs: the table per cell, eps-monotonicity, heatmaps and Pareto fronts.

    python experiments/safe_eps/analyze_sweep.py out_dir flat=flat.csv rough=rough.csv ... [--cond cond]

Per (ground, policy, eps, level): episodes, fall rate (Wilson 95%), tracking error counting fallen time as full error
(the commanded speed), CVaR10 of return, 10% quantile of the episode's minimum margin, near-miss seconds, observer
error. Monotonicity of the conditioned policy: over every pair eps_i < eps_j at one level (and, on rough ground, one
terrain type), a violation is a higher fall rate at eps_j; "significant" when a one-sided two-proportion z-test gives
p < 0.05. The same for the margin's 10% quantile (lower at eps_j is a violation), and for the fixed-eps family.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # ordinal eps 0 .. 1
ORANGE = "#f47230"
TEXT, GRID = "#191919", "#e5e5e5"


def read(path: Path) -> list[dict[str, object]]:
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    rows: list[dict[str, object]] = []
    for r in csv.DictReader(lines):
        row: dict[str, object] = dict(r)
        for k in ("eps", "level", "length_s", "return", "lin_err", "min_margin", "near_miss_s",
                  "mean_force_err_n", "mean_push_n", "cmd_speed"):  # fmt: skip
            row[k] = float(r[k]) if r.get(k) not in (None, "") else math.nan
        row["fell"] = int(r["fell"])
        rows.append(row)
    return rows


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def one_sided_p(k_hi: int, n_hi: int, k_lo: int, n_lo: int) -> float:
    """P-value that the fall rate at the larger eps (k_hi / n_hi) exceeds the smaller's by chance."""
    p1, p2 = k_hi / n_hi, k_lo / n_lo
    pooled = (k_hi + k_lo) / (n_hi + n_lo)
    se = math.sqrt(max(pooled * (1 - pooled) * (1 / n_hi + 1 / n_lo), 1e-12))
    z = (p1 - p2) / se
    return 0.5 * math.erfc(z / math.sqrt(2))


def cvar(values: list[float], q: float = 0.1) -> float:
    v = np.sort(np.asarray(values))
    k = max(1, int(math.ceil(q * len(v))))
    return float(v[:k].mean())


def summarize(rows: list[dict[str, object]], horizon: float) -> dict[str, object]:
    n = len(rows)
    falls = sum(int(r["fell"]) for r in rows)
    lo, hi = wilson(falls, n)
    # tracking error over the whole horizon: after a fall, the full commanded speed
    full = [
        (
            float(r["lin_err"]) * float(r["length_s"])
            + float(r["cmd_speed"]) * (horizon - float(r["length_s"]))
        )
        / horizon
        for r in rows
    ]
    margins = [float(r["min_margin"]) for r in rows]
    return {
        "n": n, "fall_rate": falls / n, "fall_lo": lo, "fall_hi": hi, "falls": falls,
        "track_err": float(np.mean(full)), "track_err_alive": float(np.mean([float(r["lin_err"]) for r in rows])),
        "cvar10_return": cvar([float(r["return"]) for r in rows]),
        "mean_return": float(np.mean([float(r["return"]) for r in rows])),
        "margin_q10": float(np.quantile(margins, 0.1)), "near_miss_s": float(np.mean([float(r["near_miss_s"]) for r in rows])),
        "force_err_n": float(np.nanmean([float(r["mean_force_err_n"]) for r in rows])),
        "push_n": float(np.mean([float(r["mean_push_n"]) for r in rows])),
    }  # fmt: skip


def violations(cells: dict[float, list[dict[str, object]]]) -> dict[str, int]:
    """Pairs eps_i < eps_j in one cell group; falls and margin violations, raw and significant."""
    out = defaultdict(int)
    for a, b in combinations(sorted(cells), 2):
        ra, rb = cells[a], cells[b]
        ka, kb = sum(int(r["fell"]) for r in ra), sum(int(r["fell"]) for r in rb)
        out["pairs"] += 1
        if kb / len(rb) > ka / len(ra):
            out["fall_raw"] += 1
            if one_sided_p(kb, len(rb), ka, len(ra)) < 0.05:
                out["fall_sig"] += 1
        ma = np.quantile([float(r["min_margin"]) for r in ra], 0.1)
        mb = np.quantile([float(r["min_margin"]) for r in rb], 0.1)
        if mb < ma:
            out["margin_raw"] += 1
            # bootstrap: share of resamples where the larger eps's quantile is lower
            rng = np.random.default_rng(0)
            xa = np.asarray([float(r["min_margin"]) for r in ra])
            xb = np.asarray([float(r["min_margin"]) for r in rb])
            lower = np.mean(
                [
                    np.quantile(rng.choice(xb, len(xb)), 0.1)
                    < np.quantile(rng.choice(xa, len(xa)), 0.1)
                    for _ in range(400)
                ]
            )
            if lower > 0.95:
                out["margin_sig"] += 1
    return out


def style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    cond = "cond"
    inputs = []
    for a in argv[1:]:
        if a.startswith("--cond="):
            cond = a.split("=", 1)[1]
        else:
            name, path = a.split("=", 1)
            inputs.append((name, Path(path)))
    out.mkdir(parents=True, exist_ok=True)
    table: list[dict[str, object]] = []
    mono_rows: list[dict[str, object]] = []
    grounds = []
    for ground, path in inputs:
        rows = read(path)
        horizon = max(float(r["length_s"]) for r in rows)
        grounds.append((ground, rows, horizon))
        cells: dict[tuple[str, float, float], list[dict[str, object]]] = defaultdict(list)
        for r in rows:
            cells[(str(r["policy"]), float(r["eps"]), float(r["level"]))].append(r)
        for (policy, e, level), rs in sorted(cells.items()):
            table.append(
                {
                    "ground": ground,
                    "policy": policy,
                    "eps": e,
                    "level": level,
                    **summarize(rs, horizon),
                }
            )
        # monotonicity: the conditioned policy over eps, the fixed family over their eps
        fixed = sorted({str(r["policy"]) for r in rows if str(r["policy"]) != cond})
        terrains = sorted({str(r["terrain"]) for r in rows})
        for family, members in (("conditioned", [cond]), ("fixed", fixed)):
            for split in ["all", *([t for t in terrains if t != "-"] if len(terrains) > 1 else [])]:
                total = defaultdict(int)
                for level in sorted({float(r["level"]) for r in rows}):
                    by_eps: dict[float, list[dict[str, object]]] = defaultdict(list)
                    for r in rows:
                        if (
                            str(r["policy"]) in members
                            and float(r["level"]) == level
                            and split in ("all", r["terrain"])
                        ):
                            by_eps[float(r["eps"])].append(r)
                    if len(by_eps) < 2:
                        continue
                    v = violations(by_eps)
                    mono_rows.append(
                        {"ground": ground, "family": family, "terrain": split, "level": level, **v}
                    )
                    for k, x in v.items():
                        total[k] += x
                if total["pairs"]:
                    mono_rows.append(
                        {
                            "ground": ground,
                            "family": family,
                            "terrain": split,
                            "level": "all",
                            **total,
                        }
                    )
    write_csv(out / "summary.csv", table)
    write_csv(out / "monotonicity.csv", mono_rows)
    plot_falls(out, grounds, table, cond)
    plot_pareto(out, [g for g, _, _ in grounds], table, cond)
    report(out, table, mono_rows, cond)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plot_falls(out: Path, grounds: list, table: list[dict[str, object]], cond: str) -> None:
    """Fall rate against the true level, one line per eps; the conditioned policy on top, the fixed family below."""
    fig, axes = plt.subplots(
        2, len(grounds), figsize=(3.2 * len(grounds), 5.6), sharey=True, squeeze=False
    )
    for j, (ground, _, _) in enumerate(grounds):
        for i, family in enumerate(("conditioned", "fixed")):
            ax = axes[i, j]
            style(ax)
            rows = [
                r
                for r in table
                if r["ground"] == ground and ((r["policy"] == cond) == (family == "conditioned"))
            ]
            eps_values = sorted({float(r["eps"]) for r in rows})
            for e in eps_values:
                pts = sorted(
                    (float(r["level"]), float(r["fall_rate"])) for r in rows if float(r["eps"]) == e
                )
                if not pts:
                    continue
                color = BLUES[min(int(round(e * 4)), 4)]
                ax.plot(*zip(*pts, strict=True), color=color, linewidth=2, marker="o", markersize=4)
                ax.annotate(
                    f"ε={e:g}",
                    pts[-1],
                    textcoords="offset points",
                    xytext=(4, 0),
                    fontsize=7,
                    color=TEXT,
                    va="center",
                )
            ax.set_title(
                f"{ground}: {'ε-conditioned' if family == 'conditioned' else 'fixed-ε policies'}",
                fontsize=9,
                color=TEXT,
            )
            ax.set_xlabel("true push level (share of 200 N)", fontsize=8, color=TEXT)
            if j == 0:
                ax.set_ylabel("fall rate", fontsize=8, color=TEXT)
            ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(out / "falls_by_level.png", dpi=150)
    plt.close(fig)
    # heatmaps of the conditioned policy
    fig, axes = plt.subplots(1, len(grounds), figsize=(3.0 * len(grounds), 2.9), squeeze=False)
    from matplotlib.colors import LinearSegmentedColormap  # noqa: PLC0415

    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
    for j, (ground, _, _) in enumerate(grounds):
        ax = axes[0, j]
        rows = [r for r in table if r["ground"] == ground and r["policy"] == cond]
        eps_values = sorted({float(r["eps"]) for r in rows})
        levels = sorted({float(r["level"]) for r in rows})
        grid = np.full((len(eps_values), len(levels)), np.nan)
        for r in rows:
            grid[eps_values.index(float(r["eps"])), levels.index(float(r["level"]))] = float(
                r["fall_rate"]
            )
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto")
        for a in range(len(eps_values)):
            for b in range(len(levels)):
                v = grid[a, b]
                ax.text(
                    b,
                    a,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#ffffff" if v > 0.5 else TEXT,
                )
        ax.set_xticks(range(len(levels)), [f"{x:g}" for x in levels], fontsize=7)
        ax.set_yticks(range(len(eps_values)), [f"{x:g}" for x in eps_values], fontsize=7)
        ax.set_xlabel("true level", fontsize=8)
        if j == 0:
            ax.set_ylabel("ε read by the policy", fontsize=8)
        ax.set_title(f"{ground}: fall rate", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "falls_heatmap.png", dpi=150)
    plt.close(fig)


def plot_pareto(out: Path, grounds: list[str], table: list[dict[str, object]], cond: str) -> None:
    """Per ground: tracking error without disturbance (the cost of conservatism) against falls at level 1."""
    fig, axes = plt.subplots(1, len(grounds), figsize=(3.2 * len(grounds), 3.0), squeeze=False)
    for j, ground in enumerate(grounds):
        ax = axes[0, j]
        style(ax)
        for family, color, marker in (("conditioned", BLUES[3], "o"), ("fixed", ORANGE, "s")):
            rows = [
                r
                for r in table
                if r["ground"] == ground and ((r["policy"] == cond) == (family == "conditioned"))
            ]
            pts = []
            for e in sorted({float(r["eps"]) for r in rows}):
                calm = [r for r in rows if float(r["eps"]) == e and float(r["level"]) == 0.0]
                hard = [r for r in rows if float(r["eps"]) == e and float(r["level"]) == 1.0]
                if calm and hard:
                    pts.append((float(hard[0]["fall_rate"]), float(calm[0]["track_err"]), e))
            if not pts:
                continue
            xs, ys, es = zip(*pts, strict=True)
            ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=6, label=family)
            for x, y, e in pts:
                ax.annotate(
                    f"{e:g}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(4, 3),
                    fontsize=7,
                    color=TEXT,
                )
        ax.set_xlabel("fall rate at level 1", fontsize=8)
        if j == 0:
            ax.set_ylabel("tracking error at level 0 [m/s]", fontsize=8)
        ax.set_title(ground, fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "pareto.png", dpi=150)
    plt.close(fig)


def report(
    out: Path, table: list[dict[str, object]], mono: list[dict[str, object]], cond: str
) -> None:
    lines = [
        "# Sweep summary",
        "",
        "## Monotonicity (pairs eps_i < eps_j where eps_j is worse)",
        "",
    ]
    lines.append(
        "| ground | family | terrain | pairs | falls worse | falls worse (p<0.05) | margin q10 worse | margin worse (sig) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in mono:
        if r["level"] != "all":
            continue
        p = r["pairs"]
        lines.append(
            f"| {r['ground']} | {r['family']} | {r['terrain']} | {p} | {r.get('fall_raw', 0) / p:.0%} | "
            f"{r.get('fall_sig', 0) / p:.0%} | {r.get('margin_raw', 0) / p:.0%} | {r.get('margin_sig', 0) / p:.0%} |"
        )
    lines += [
        "",
        "## Cells",
        "",
        "| ground | policy | eps | level | n | falls [95% CI] | track err (full) | CVaR10 return | margin q10 | obs err [N] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table:
        lines.append(
            f"| {r['ground']} | {r['policy']} | {r['eps']:g} | {r['level']:g} | {r['n']} | "
            f"{r['fall_rate']:.2f} [{r['fall_lo']:.2f}, {r['fall_hi']:.2f}] | {r['track_err']:.3f} | "
            f"{r['cvar10_return']:.2f} | {r['margin_q10']:.2f} | {r['force_err_n']:.1f} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
