"""The Mixed benchmark: every policy on the Mixed tiles, the material and long strips, and the course.

Run: `uv run experiments/mixed_benchmark.py ppo=<run>/model_1499.pt rma=<phase-2 run>/model_999.pt ...
[--tiles-only oracle=<rma phase-1 run>/model_1499.pt]`; a label given several times (one checkpoint per training
seed) is one method, its seeds pooled.

The tiles run on PhysX (the training simulator) and on Newton (the course's and every strip's but gravel's),
which separates the simulator change from the new grounds. Each condition is one `oamt-eval` run of every policy,
in its own process (all policies in one rollout, each on its own envs, but on gravel), saved as `<out>/<condition>.json`; `<out>` defaults to `logs/mixed_benchmark/<hash of
conditions, policies and seed>`, and a condition whose file exists is skipped, so a crashed run resumes. RMA
checkpoints are evaluated through an export (`oamt-eval export`), made here. Every value comes with a 95% bootstrap
interval over the episodes and, for a method with several seeds, over its seeds.
"""

import hashlib
import importlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from math import nan
from pathlib import Path

import cyclopts
import gymnasium as gym

from oamt.course.env import OUTCOMES as COURSE_OUTCOMES
from oamt.stats import bootstrap_interval
from oamt.strip.layout import PITS
from oamt.tasks import material_task

TILES = "Oamt-Bench-Mixed-Tiles-AnymalD"
TILE_ARGS = ["--num-envs", "800", "--episodes-per-env", "1"]
# one crossing per env, the material suite's speeds cycled over the envs: 32 crossings each
STRIP_ARGS = ["--num-envs", "96", "--episodes-per-env", "1"]
STRIP_ARGS += ["--overrides", "env.commands.base_velocity.speeds=[0.5,0.75,1.0]"]
# 64 crossings: a share's 95% interval is at most about +-0.12
LONG_ARGS = ["--num-envs", "64", "--episodes-per-env", "1"]


# every policy in one rollout, each on its own envs; not gravel, whose scene takes superlinearly long to build
BATCH = ["--batch"]


def _batch(ground: str) -> list[str]:
    return [] if ground == "gravel" else BATCH


CONDITIONS: dict[str, tuple[str, list[str]]] = {
    "tiles_ovphysx": (TILES, [*TILE_ARGS, *BATCH, "--physics", "ovphysx"]),
    "tiles_newton": (TILES, [*TILE_ARGS, *BATCH, "--physics", "newton_mjwarp"]),
    **{f"strip_{g}": (material_task(g), [*STRIP_ARGS, *_batch(g)]) for g in PITS},
    **{f"long_{g}": (material_task(g, long=True), [*LONG_ARGS, *_batch(g)]) for g in PITS},
    "course": ("Oamt-Course-AnymalD", ["--num-envs", "64", "--episodes-per-env", "1", *BATCH]),
}

app = cyclopts.App(help=__doc__)


def _policy(label: str, path: str) -> str:
    """`label=path` as `oamt-eval` takes it; an RMA checkpoint becomes its export."""
    checkpoint = Path(path).resolve()
    run = checkpoint.parent
    # RMA runs name their models and algorithm by class path (`oamt.rma.models:RMAActor`, ...); their runner needs
    # env_factors, which the eval envs lack, so they are evaluated through a TorchScript export
    if "oamt.rma" not in (run / "params" / "agent.yaml").read_text():
        return f"{label}={checkpoint}"
    exported = run / "exported" / checkpoint.name
    if not exported.exists():
        task = json.loads((run / "run.json").read_text())["task"]
        cmd = [sys.executable, "-m", "oamt.cli.eval", "export", task, str(checkpoint)]
        subprocess.run(cmd, check=True)
    return f"{label}={exported}"


def _policies(specs: list[str] | tuple[str, ...]) -> list[str]:
    """`label=path` specs for `oamt-eval`; a label given several times becomes `label/0`, `label/1`, ..."""
    pairs = [spec.split("=", 1) for spec in specs]
    seeds = defaultdict(list)
    for label, path in pairs:
        seeds[label].append(path)
    return [
        _policy(label if len(paths) == 1 else f"{label}/{i}", path)
        for label, paths in seeds.items()
        for i, path in enumerate(paths)
    ]


@app.default
def main(
    policies: list[str],
    *,
    tiles_only: tuple[str, ...] = (),
    seed: int = 42,
    out: Path | None = None,
) -> None:
    """Run every condition on `policies`, then print the summary tables.

    Args:
        policies: `label=path`, one per checkpoint; repeat a label for a method's seeds.
        tiles_only: `label=path` of policies that read Mixed-only groups (the RMA oracle reads `env_factors`).
        seed: Evaluation seed (`oamt-eval --seed`).
        out: Results directory.
    """
    specs, tile_specs = _policies(policies), _policies(tiles_only)
    spelled = json.dumps(
        {"conditions": CONDITIONS, "policies": [specs, tile_specs], "seed": seed}, sort_keys=True
    )
    out = out or Path("logs/mixed_benchmark") / hashlib.sha1(spelled.encode()).hexdigest()[:8]
    for name, (task, args) in CONDITIONS.items():
        path = out / f"{name}.json"
        if not path.exists():
            run = [*specs, *tile_specs] if task == TILES else specs
            cmd = [sys.executable, "-m", "oamt.cli.eval", task, *run, *args]
            subprocess.run([*cmd, "--seed", str(seed), "--output", str(path)], check=True)
    summarize(out)


Estimate = tuple[float, float, float]  # value, 95% interval


def _estimates(out: Path, condition: str) -> dict[str, dict[str, Estimate]]:
    """Per method, its env's episode summary with bootstrap intervals, the method's seeds pooled."""
    data = json.loads((out / f"{condition}.json").read_text())
    entry_point = gym.spec(data["task"]).entry_point
    assert isinstance(entry_point, str)
    module, name = entry_point.split(":")
    summary = getattr(importlib.import_module(module), name).episode_log
    seeds: defaultdict[str, list[list[dict[str, object]]]] = defaultdict(list)
    for label, result in data["results"].items():
        seeds[label.split("/")[0]].append(result["episodes"])
    estimates = {}
    for method, groups in seeds.items():
        intervals = bootstrap_interval(summary, groups)
        values = summary([r for g in groups for r in g])
        estimates[method] = {k: (v, *intervals.get(k, (nan, nan))) for k, v in values.items()}
    return estimates


def _cell(estimate: Estimate | None, digits: int) -> str:
    if estimate is None:
        return "-"
    v, lo, hi = estimate
    return f"{v:.{digits}f} [{lo:.{digits}f},{hi:.{digits}f}]"


def _table(title: str, rows: dict[str, dict[str, str]]) -> str:
    labels = list(next(iter(rows.values())))
    w = 2 + max(10, *map(len, labels), *(len(v) for cells in rows.values() for v in cells.values()))
    lines = [title, f"{'':>24}" + "".join(f"{label:>{w}}" for label in labels)]
    lines += [
        f"{row:>24}" + "".join(f"{v:>{w}}" for v in cells.values()) for row, cells in rows.items()
    ]
    return "\n".join(lines)


def summarize(out: Path) -> None:
    """Tile groups, the simulator change, the strip and course outcomes; each value with its 95% interval.

    Printed and written to `<out>/summary.txt`.
    """
    physx, newton = _estimates(out, "tiles_ovphysx"), _estimates(out, "tiles_newton")
    groups = sorted(
        {k.split("/")[1] for m in physx.values() for k in m},
        # terrain types, then the compliant tiles by stiffness (rigid last), then "all"
        key=lambda g: (
            g == "all",
            g.startswith("compliant"),
            float(g.split("=")[1]) if "=" in g else math.inf,
            g,
        ),
    )

    def table(
        title: str, ests: dict[str, dict[str, Estimate]], keys: dict[str, str], digits: int
    ) -> str:
        """One row per `keys` entry (row name -> summary key), one column per method."""
        return _table(
            title,
            {
                row: {m: _cell(e.get(key), digits) for m, e in ests.items()}
                for row, key in keys.items()
            },
        )

    tables = [
        table("Mixed tiles on PhysX: fell", physx, {g: f"Tiles/{g}/fell" for g in groups}, 2),
        table(
            "Mixed tiles on PhysX: lin err [m/s] (robots that did not fall)",
            physx,
            {g: f"Tiles/{g}/lin_vel_err" for g in groups},
            3,
        ),
        *(
            table(
                f"Simulator change, all tiles: {stat}",
                {
                    m: {
                        "PhysX": physx[m][f"Tiles/all/{stat}"],
                        "Newton": newton[m][f"Tiles/all/{stat}"],
                    }
                    for m in physx
                },
                {"PhysX": "PhysX", "Newton": "Newton"},
                3,
            )
            for stat in ("fell", "lin_vel_err")
        ),
    ]
    strips = {c: _estimates(out, c) for c in CONDITIONS if c.startswith(("strip_", "long_"))}
    for outcome in ("crossed", "fell"):
        tables.append(
            _table(
                f"Strips: Crossing/{outcome}",
                {
                    c: {m: _cell(e.get(f"Crossing/{outcome}"), 2) for m, e in ests.items()}
                    for c, ests in strips.items()
                },
            )
        )
    course = _estimates(out, "course")
    tables.append(
        table(
            "Course: share of episodes ended by, pits cleared (of 6), progress [m]",
            course,
            {key: f"Course/{key}" for key in (*COURSE_OUTCOMES, "pits_cleared", "progress_m")},
            2,
        )
    )
    note = (
        "value [95% interval]; a share of 0 or 1 has the interval [0,0] or [1,1], though a rerun can still see an"
        " event (with n episodes, up to 3/n)"
    )
    report = "\n\n".join([note, *tables])
    (out / "summary.txt").write_text(report + "\n")
    print(report)  # noqa: T201  # experiment report


if __name__ == "__main__":
    app()
