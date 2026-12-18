"""Workstreams 2-4: tables, regret and eps(t) traces from `scenarios.py` outputs.

    python experiments/safe_eps/analyze_scenarios.py out_dir run_dir [run_dir ...]

Per (scenario, tuner), over its robots: fall rate, tracking error over the whole scenario (after a fall, the full
0.7 m/s), mean eps and mean requirement, the rate of steps whose true force exceeded the budget, the observed loss
rate (the tuner's own, force estimate above eps or a near miss), near misses, backstop share, false tightenings and
eps oscillations per minute, over-conservative seconds (eps > need + 0.2), and re-tightening after each step up.
Regret against the best fixed eps in hindsight (fixed eps on the same conditioned policy): `safe_best` is the fixed eps
with the lowest tracking error among those whose fall rate is within 5 points of the safest fixed eps; regret is the
tuner's tracking error and fall rate minus that one's.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GRAY, ORANGE, TEXT, GRID = "#1b64be", "#9c9c9c", "#f47230", "#191919", "#e5e5e5"
SPEED, DT = 0.7, 0.02
DURATIONS = {
    "calm": 60, "push_train": 60, "payload": 60, "steps": 60, "terrain": 70, "terrain_push": 70,
    "rare_60": 120, "rare_20": 120, "rare_8": 120, "false_alarm": 120, "adversarial": 120, "regime": 120,
    "relax": 90, "relax_lane": 70,
}  # fmt: skip


def read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    return list(
        csv.DictReader(line for line in path.read_text().splitlines() if not line.startswith("#"))
    )


def f(x: str) -> float:
    try:
        return float(x)
    except ValueError:
        return math.nan


def summarize(
    runs: list[dict[str, str]], events: list[dict[str, str]], duration: float
) -> dict[str, float]:
    n = len(runs)
    total = duration / DT
    steps = np.array([f(r["steps"]) for r in runs])
    lin = np.array([f(r["lin_err"]) for r in runs])
    full = (lin * steps + SPEED * np.clip(total - steps, 0, None)) / total
    minutes = steps * DT / 60
    calm_min = np.array([f(r["calm_s"]) for r in runs]) / 60
    w = steps / steps.sum()
    sched = [e for e in events if e["kind"] == "schedule"]
    inj = [e for e in events if e["kind"] == "injected"]
    ret = np.array([f(e["retighten_s"]) for e in sched])
    return {
        "n": n,
        "fall_rate": float(np.mean([int(r["fell"]) for r in runs])),
        "track_err": float(full.mean()),
        "mean_eps": float(np.sum(w * [f(r["mean_eps"]) for r in runs])),
        "mean_need": float(np.sum(w * [f(r["mean_need"]) for r in runs])),
        "exceed_rate": float(np.sum(w * [f(r["exceed_rate"]) for r in runs])),
        "exceed_big_rate": float(np.sum(w * [f(r.get("exceed_big_rate", "nan")) for r in runs])),
        "obs_loss_rate": float(np.sum(w * [f(r["obs_loss_rate"]) for r in runs])),
        "near_miss_rate": float(np.sum(w * [f(r["near_miss_rate"]) for r in runs])),
        "backstop_rate": float(np.sum(w * [f(r["backstop_rate"]) for r in runs])),
        "false_tight_per_min": float(
            sum(f(r["false_tightenings"]) for r in runs) / max(calm_min.sum(), 1e-9)
        ),
        "osc_per_min": float(sum(f(r["oscillations"]) for r in runs) / max(minutes.sum(), 1e-9)),
        "over_cons_share": float(
            sum(f(r["over_conservative_s"]) for r in runs) / max(steps.sum() * DT, 1e-9)
        ),
        "retighten_med_s": float(np.nanmedian(ret))
        if len(ret) and not np.all(np.isnan(ret))
        else math.nan,
        "retighten_never": float(np.mean(np.isnan(ret))) if len(ret) else math.nan,
        "t_relax_med_s": float(np.nanmedian([f(r.get("t_relax", "nan")) for r in runs]))
        if any(not math.isnan(f(r.get("t_relax", "nan"))) for r in runs)
        else math.nan,
        "cot": float(
            sum(f(r.get("energy_j", "nan")) for r in runs)
            / max(
                sum(
                    f(r.get("mass_kg", "nan")) * 9.81 * f(r.get("distance_m", "nan")) for r in runs
                ),
                1e-9,
            )
        ),
        "power_w": float(
            sum(f(r.get("energy_j", "nan")) for r in runs) / max(steps.sum() * DT, 1e-9)
        ),
        "events": len(sched),
        "inj_events": len(inj),
        "inj_peak_eps": float(np.mean([f(e["peak_eps"]) for e in inj])) if inj else math.nan,
        "inj_fell_after": float(np.mean([e["fell_after"] == "True" for e in inj]))
        if inj
        else math.nan,
    }


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    table: list[dict[str, object]] = []
    traces: dict[str, list[dict[str, str]]] = defaultdict(list)
    for run_dir in map(Path, argv[1:]):
        runs, events = read(run_dir / "runs.csv"), read(run_dir / "events.csv")
        for t in read(run_dir / "traces.csv"):
            traces[f"{run_dir.name}_{t['scenario']}"].append(t)
        groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for r in runs:
            groups[(r["scenario"], r["tuner"])].append(r)
        ev: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for e in events:
            ev[(e["scenario"], e["tuner"])].append(e)
        for (scenario, tuner), rs in sorted(groups.items()):
            row = {"run": run_dir.name, "scenario": scenario, "tuner": tuner}
            table.append(row | summarize(rs, ev[(scenario, tuner)], DURATIONS.get(scenario, 60)))
    # regret against the best fixed eps in hindsight, per run and scenario
    for key in {(r["run"], r["scenario"]) for r in table}:
        rows = [r for r in table if (r["run"], r["scenario"]) == key]
        fixed = [r for r in rows if str(r["tuner"]).startswith("fixed")]
        if not fixed:
            continue
        safest = min(float(r["fall_rate"]) for r in fixed)
        ok = [r for r in fixed if float(r["fall_rate"]) <= safest + 0.05]
        best = min(ok, key=lambda r: float(r["track_err"]))
        for r in rows:
            r["safe_best"] = best["tuner"]
            r["regret_track"] = float(r["track_err"]) - float(best["track_err"])
            r["regret_falls"] = float(r["fall_rate"]) - float(best["fall_rate"])
    write(out / "scenarios.csv", table)
    report(out / "scenarios.md", table)
    for scenario, rows in traces.items():
        plot_traces(out / f"trace_{scenario}.png", scenario, rows)


def write(path: Path, rows: list[dict[str, object]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def report(path: Path, table: list[dict[str, object]]) -> None:
    cols = [
        ("fall_rate", "falls", ".2f"), ("track_err", "track err", ".3f"), ("mean_eps", "mean ε", ".2f"),
        ("mean_need", "need", ".2f"), ("exceed_rate", "F>ε", ".3f"), ("exceed_big_rate", "F>ε+20N", ".3f"), ("obs_loss_rate", "loss", ".3f"),
        ("near_miss_rate", "near miss", ".3f"), ("backstop_rate", "backstop", ".3f"),
        ("false_tight_per_min", "false tight/min", ".2f"), ("osc_per_min", "osc/min", ".2f"),
        ("over_cons_share", "over-cons", ".2f"), ("power_w", "power W", ".0f"), ("cot", "COT", ".2f"), ("retighten_med_s", "retighten s", ".2f"),
        ("retighten_never", "never", ".2f"), ("t_relax_med_s", "relax s", ".1f"), ("inj_peak_eps", "inj peak ε", ".2f"),
        ("regret_track", "regret track", "+.3f"), ("regret_falls", "regret falls", "+.2f"),
    ]  # fmt: skip
    lines = ["# Scenario results", ""]
    for scenario in sorted({str(r["scenario"]) for r in table}):
        rows = [r for r in table if r["scenario"] == scenario]
        best = rows[0].get("safe_best", "-")
        lines += [
            f"## {scenario} (n per tuner {rows[0]['n']}; best fixed in hindsight: {best})",
            "",
        ]
        lines.append("| run | tuner | " + " | ".join(c[1] for c in cols) + " |")
        lines.append("|---|---|" + "---|" * len(cols))
        for r in rows:
            cells = []
            for k, _, fmt in cols:
                v = r.get(k, math.nan)
                cells.append(
                    "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)
                )
            lines.append(f"| {r['run']} | {r['tuner']} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines))


def plot_traces(path: Path, scenario: str, rows: list[dict[str, str]]) -> None:
    """eps(t) of one robot per tuner (blue), the requirement (gray step) and the observed force (orange, thin)."""
    tuners = sorted({r["tuner"] for r in rows}, key=lambda t: (not t.startswith("fixed"), t))
    tuners = [t for t in tuners if not t.startswith("fixed") or t in ("fixed1.00",)]
    fig, axes = plt.subplots(
        len(tuners), 1, figsize=(8, 1.25 * len(tuners) + 0.6), sharex=True, squeeze=False
    )
    for ax, tuner in zip(axes[:, 0], tuners, strict=True):
        mine = [r for r in rows if r["tuner"] == tuner]
        env = min(int(r["env"]) for r in mine)
        mine = sorted((r for r in mine if int(r["env"]) == env), key=lambda r: f(r["t"]))
        t = [f(r["t"]) for r in mine]
        ax.plot(
            t,
            [min(f(r["force_obs"]), 1.4) for r in mine],
            color=ORANGE,
            linewidth=0.8,
            alpha=0.8,
            label="|F̂| / F_max",
        )
        ax.step(
            t,
            [f(r["need"]) for r in mine],
            color=GRAY,
            linewidth=1.5,
            where="post",
            label="true requirement",
        )
        ax.plot(t, [f(r["eps"]) for r in mine], color=BLUE, linewidth=2, label="ε")
        bs = [f(r["t"]) for r in mine if r["backstop"] == "True"]
        if bs:
            ax.plot(bs, [1.35] * len(bs), "|", color=TEXT, markersize=4, label="backstop")
        ax.set_ylim(-0.05, 1.45)
        ax.set_ylabel(tuner, fontsize=7, rotation=0, ha="right", va="center")
        ax.tick_params(labelsize=7)
        ax.grid(True, color=GRID, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if mine and mine[-1].get("segment", "flat") != "flat":
            seg, start = None, None
            for r in mine:
                if r["segment"] != seg:
                    if seg is not None:
                        ax.text(
                            (start + f(r["t"])) / 2, 1.38, seg, fontsize=6, ha="center", color=TEXT
                        )
                    seg, start = r["segment"], f(r["t"])
    axes[0, 0].legend(
        fontsize=6.5, ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.45)
    )
    axes[-1, 0].set_xlabel("time [s]", fontsize=8)
    fig.suptitle(f"{scenario}: ε(t) per tuner, one robot each", fontsize=9, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
