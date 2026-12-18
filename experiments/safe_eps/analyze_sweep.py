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
        row["episode"] = int(r["episode"])
        row["replica"] = int(r["replica"]) if r.get("replica") else int(r["env"])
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


def mcnemar_p(worse: int, better: int) -> float:
    """One-sided exact McNemar: P(at least `worse` of the discordant pairs go the larger eps's bad way) under 1/2."""
    n = worse + better
    return sum(math.comb(n, k) for k in range(worse, n + 1)) / 2**n if n else 1.0


def bh(pvalues: list[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg rejections at FDR q."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    cutoff = 0
    for rank, i in enumerate(order, 1):
        if pvalues[i] <= q * rank / len(pvalues):
            cutoff = rank
    keep = set(order[:cutoff])
    return [i in keep for i in range(len(pvalues))]


def trend(groups: list[list[tuple[float, int]]]) -> dict[str, float]:
    """Cochran-Armitage test of falls against eps, stratified (summed over strata, here the levels).

    Each stratum is a list of (eps, fell). z < 0: falls decrease as eps grows (the ordering holds); z > 0: they
    increase. `slope`: the stratum-weighted least-squares change of the fall rate from eps 0 to 1.
    """
    num = var = sxy = sxx = 0.0
    for g in groups:
        if len(g) < 2:
            continue
        x = np.array([e for e, _ in g])
        y = np.array([f for _, f in g], dtype=float)
        p = y.mean()
        xc = x - x.mean()
        num += float((xc * y).sum())
        var += float(p * (1 - p) * (xc**2).sum())
        sxy += float((xc * (y - p)).sum())
        sxx += float((xc**2).sum())
    z = num / math.sqrt(var) if var > 0 else 0.0
    return {
        "z": z,
        "p_two_sided": math.erfc(abs(z) / math.sqrt(2)),
        "slope": sxy / sxx if sxx else 0.0,
    }


def violations(cells: dict[float, list[dict[str, object]]]) -> list[dict[str, object]]:
    """Every pair eps_i < eps_j in one cell group, falls paired by (replica, episode): the same tile and repeat.

    Per pair: the fall rates, the one-sided exact McNemar p that eps_j falls more, and whether the margin's 10%
    quantile is lower at eps_j.
    """
    out = []
    for a, b in combinations(sorted(cells), 2):
        ra = {(r["replica"], r["episode"]): r for r in cells[a]}
        rb = {(r["replica"], r["episode"]): r for r in cells[b]}
        keys = sorted(set(ra) & set(rb))
        if not keys:
            continue
        worse = sum(1 for k in keys if int(rb[k]["fell"]) > int(ra[k]["fell"]))
        better = sum(1 for k in keys if int(rb[k]["fell"]) < int(ra[k]["fell"]))
        fa = sum(int(ra[k]["fell"]) for k in keys) / len(keys)
        fb = sum(int(rb[k]["fell"]) for k in keys) / len(keys)
        ma = np.quantile([float(ra[k]["min_margin"]) for k in keys], 0.1)
        mb = np.quantile([float(rb[k]["min_margin"]) for k in keys], 0.1)
        out.append(
            {
                "eps_lo": a, "eps_hi": b, "n": len(keys), "fall_lo": fa, "fall_hi": fb,
                "fall_worse": fb > fa, "p": mcnemar_p(worse, better), "margin_worse": bool(mb < ma),
            }
        )  # fmt: skip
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
    pair_rows: list[dict[str, object]] = []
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
        splits = ["all", *([t for t in terrains if t != "-"] if len(terrains) > 1 else [])]
        for family, members in (("conditioned", [cond]), ("fixed", fixed)):
            for split in splits:
                pairs = []
                for level in sorted({float(r["level"]) for r in rows}):
                    by_eps: dict[float, list[dict[str, object]]] = defaultdict(list)
                    for r in rows:
                        if (
                            str(r["policy"]) in members
                            and float(r["level"]) == level
                            and split in ("all", r["terrain"])
                        ):
                            by_eps[float(r["eps"])].append(r)
                    if len(by_eps) >= 2:
                        pairs += [p | {"level": level} for p in violations(by_eps)]
                if not pairs:
                    continue
                # a pair with both rates at 0 (or both at 1) cannot show a violation
                informative = [
                    p
                    for p in pairs
                    if not (p["fall_lo"] == p["fall_hi"] and p["fall_lo"] in (0.0, 1.0))
                ]
                rejected = bh([float(p["p"]) for p in pairs])
                strata = []
                for level in sorted({float(r["level"]) for r in rows}):
                    strata.append(
                        [
                            (float(r["eps"]), int(r["fell"]))
                            for r in rows
                            if str(r["policy"]) in members
                            and float(r["level"]) == level
                            and split in ("all", r["terrain"])
                        ]
                    )
                tr = trend(strata)
                hard = trend(
                    [
                        g
                        for g, level in zip(
                            strata, sorted({float(r["level"]) for r in rows}), strict=True
                        )
                        if level >= 0.75
                    ]
                )
                for p, rej in zip(pairs, rejected, strict=True):
                    pair_rows.append(
                        {
                            "ground": ground,
                            "family": family,
                            "terrain": split,
                            **p,
                            "bh_reject": rej,
                        }
                    )
                mono_rows.append(
                    {
                        "ground": ground, "family": family, "terrain": split, "pairs": len(pairs),
                        "informative": len(informative), "fall_worse": sum(p["fall_worse"] for p in pairs),
                        "fall_worse_p05": sum(float(p["p"]) < 0.05 for p in pairs),
                        "expected_false_p05": round(0.05 * len(informative), 1),
                        "fall_worse_bh": sum(rejected), "margin_worse": sum(p["margin_worse"] for p in pairs),
                        "trend_z": round(tr["z"], 2), "trend_p": tr["p_two_sided"], "trend_slope": round(tr["slope"], 3),
                        "trend_hard_z": round(hard["z"], 2), "trend_hard_slope": round(hard["slope"], 3),
                    }
                )  # fmt: skip
    write_csv(out / "summary.csv", table)
    write_csv(out / "monotonicity.csv", mono_rows)
    write_csv(out / "monotonicity_pairs.csv", pair_rows)
    plot_falls(out, grounds, table, cond)
    plot_pareto(out, [g for g, _, _ in grounds], table, cond)
    plot_trend(out, mono_rows)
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
    """Fall rate and tracking error against the true level; then the conditioned policy's fall-rate heatmap."""
    for metric, label, name, ylim in (
        ("fall_rate", "fall rate", "falls_by_level.png", (-0.02, 1.02)),
        ("track_err", "tracking error, falls as full [m/s]", "tracking_by_level.png", None),
    ):
        plot_by_level(out / name, grounds, table, cond, metric, label, ylim)
    heatmaps(out, grounds, table, cond)


def plot_by_level(
    path: Path,
    grounds: list,
    table: list[dict[str, object]],
    cond: str,
    metric: str,
    label: str,
    ylim: tuple[float, float] | None,
) -> None:
    """`metric` against the true level, one line per eps: per ground, the conditioned policy above the fixed family."""
    cols = min(5, len(grounds))
    blocks = math.ceil(len(grounds) / cols)
    fig, axes = plt.subplots(
        2 * blocks, cols, figsize=(3.0 * cols, 2.5 * 2 * blocks), sharey=True, squeeze=False
    )
    for ax in axes.flat:
        ax.set_visible(False)
    for j, (ground, _, _) in enumerate(grounds):
        for i, family in enumerate(("conditioned", "fixed")):
            ax = axes[2 * (j // cols) + i, j % cols]
            ax.set_visible(True)
            style(ax)
            rows = [
                r
                for r in table
                if r["ground"] == ground and ((r["policy"] == cond) == (family == "conditioned"))
            ]
            for e in sorted({float(r["eps"]) for r in rows}):
                pts = sorted(
                    (float(r["level"]), float(r[metric])) for r in rows if float(r["eps"]) == e
                )
                color = BLUES[min(int(round(e * 4)), 4)]
                ax.plot(
                    *zip(*pts, strict=True), color=color, linewidth=2, marker="o", markersize=3.5,
                    label=f"ε = {e:g}",
                )  # fmt: skip
            name = "ε-conditioned" if family == "conditioned" else "fixed-ε policies"
            ax.set_title(f"{ground}: {name}", fontsize=8.5, color=TEXT)
            if i == 1:
                ax.set_xlabel("true push level (× 200 N)", fontsize=7.5, color=TEXT)
            if j % cols == 0:
                ax.set_ylabel(label, fontsize=7.5, color=TEXT)
            if ylim is not None:
                ax.set_ylim(*ylim)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trend(out: Path, mono: list[dict[str, object]]) -> None:
    """Per ground, the fall-rate change from eps 0 to 1 (Cochran-Armitage slope): conditioned against fixed."""
    rows = [r for r in mono if r["terrain"] == "all"]
    grounds = list(dict.fromkeys(str(r["ground"]) for r in rows))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    style(ax)
    width = 0.38
    for k, (family, color) in enumerate((("conditioned", BLUES[3]), ("fixed", ORANGE))):
        vals = [
            next(
                (
                    float(r["trend_slope"])
                    for r in rows
                    if r["ground"] == g and r["family"] == family
                ),
                0.0,
            )
            for g in grounds
        ]
        xs = [i + (k - 0.5) * width for i in range(len(grounds))]
        ax.bar(
            xs,
            vals,
            width=width - 0.04,
            color=color,
            label=f"{family}-ε" if family == "fixed" else "ε-conditioned",
        )
    ax.axhline(0, color=TEXT, linewidth=0.8)
    ax.set_xticks(range(len(grounds)), grounds, rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("Δ fall rate, ε 0 → 1", fontsize=8, color=TEXT)
    ax.set_title(
        "Larger ε, fewer falls? (below 0 = yes; all levels pooled)", fontsize=9, color=TEXT
    )
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "trend.png", dpi=150)
    plt.close(fig)


def heatmaps(out: Path, grounds: list, table: list[dict[str, object]], cond: str) -> None:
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
        "## Monotonicity: pairs eps_i < eps_j at one level where eps_j falls more",
        "",
        "Falls paired by tile and repeat; one-sided exact McNemar; Benjamini-Hochberg at FDR 0.05 within each row. "
        "Informative pairs: not both 0% or both 100%. Margin worse: the 10% quantile of the episode minimum margin is "
        "lower at eps_j.",
        "",
        "Trend: stratified Cochran-Armitage over all eps (strata = levels); z < 0 means fewer falls at larger eps; slope "
        "= change of the fall rate from eps 0 to 1; 'hard' = levels 0.75 and up only.",
        "",
        "| ground | family | terrain | pairs | informative | falls worse | p<0.05 (expected by chance) | BH | margin worse "
        "| trend z | trend p | slope | hard z | hard slope |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in mono:
        lines.append(
            f"| {r['ground']} | {r['family']} | {r['terrain']} | {r['pairs']} | {r['informative']} | "
            f"{r['fall_worse']} | {r['fall_worse_p05']} ({r['expected_false_p05']}) | {r['fall_worse_bh']} | "
            f"{r['margin_worse']} | {r['trend_z']} | {r['trend_p']:.3f} | {r['trend_slope']:+.3f} | "
            f"{r['trend_hard_z']} | {r['trend_hard_slope']:+.3f} |"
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
