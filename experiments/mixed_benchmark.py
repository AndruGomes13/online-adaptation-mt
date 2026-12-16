"""The Mixed benchmark: the Mixed tiles, the material and long strips, the course, and the arena paths and tracking.

The tiles run on PhysX and on Newton; the arena tasks are the ANYmal-D's only.

Run: `uv run experiments/mixed_benchmark.py ppo=<run>/model_1499.pt rma=<phase-2 run>/model_999.pt ...
[--tiles-only oracle=<rma phase-1 run>/model_1499.pt] [--robot G1]`; a label given several times (one checkpoint per
training seed) is one method, its seeds pooled.

The tiles on both simulators separate the simulator change from the new grounds. Each condition is one `oamt-eval`
process, saved as `<out>/<condition>.json`, and a condition whose file exists is skipped, so a crashed run resumes.
A file made with other policies or another seed stops the run. `<out>` defaults to a hash of the conditions, policies
and seed, not of the code: pass a new `--out` after a code change.
"""

import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import cyclopts
import gymnasium as gym
from gymnasium.envs.registration import load_env_creator

from oamt.course.env import OUTCOMES as COURSE_OUTCOMES
from oamt.stats import bootstrap_interval
from oamt.strip.layout import PITS
from oamt.tasks import arena_task, material_task

Robot = Literal["AnymalD", "G1"]
EVAL = [sys.executable, "-m", "oamt.cli.eval"]
TILE_ARGS = ["--episodes-per-env", "1"]
# one crossing per env, the material suite's speeds cycled over the envs: 32 per speed
STRIP_ARGS = ["--num-envs", "96", "--episodes-per-env", "1"]
STRIP_ARGS += ["--overrides", "env.commands.base_velocity.speeds=[0.5,0.75,1.0]"]
# 64 crossings or course runs: a share's 95% interval is at most about +-0.12
ARGS_64 = ["--num-envs", "64", "--episodes-per-env", "1"]
# the arena tasks' own envs: 4 runs of each (path, speed) pair and 6 of each profile; on gravel 1 and 2
ARENA_ARGS = ["--episodes-per-env", "1"]


def conditions(robot: Robot) -> dict[str, tuple[str, list[str]]]:
    """Each condition's task and `oamt-eval` arguments, for `robot`."""
    tiles = f"Oamt-Bench-Mixed-Tiles-{robot}"
    return {
        "tiles_ovphysx": (tiles, [*TILE_ARGS, "--physics", "ovphysx"]),
        "tiles_newton": (tiles, [*TILE_ARGS, "--physics", "newton_mjwarp"]),
        **{f"strip_{g}": (material_task(g, long=False, robot=robot), STRIP_ARGS) for g in PITS},
        **{f"long_{g}": (material_task(g, long=True, robot=robot), ARGS_64) for g in PITS},
        "course": (f"Oamt-Course-{robot}", ARGS_64),
        **{
            f"{kind.lower()}_{g}": (arena_task(kind, g, robot), ARENA_ARGS)
            for kind in ("Paths", "Tracking")
            for g in (PITS if robot == "AnymalD" else ())
        },
    }


app = cyclopts.App(help=__doc__)


def _policy(label: str, path: str) -> str:
    """`label=path` as `oamt-eval` takes it; an RMA checkpoint becomes its export."""
    checkpoint = Path(path).resolve()
    run = checkpoint.parent
    # phase 2 saves no `actor`; phase 1's reads `env_factors`, which no strip or course has
    if "oamt.rma" not in (run / "params" / "agent.yaml").read_text():
        return f"{label}={checkpoint}"
    exported = run / "exported" / checkpoint.name
    if not exported.exists():
        subprocess.run([*EVAL, "export", str(checkpoint)], check=True)
    return f"{label}={exported}"


def _policies(specs: Sequence[str]) -> list[str]:
    """`label=path` specs for `oamt-eval`; a label given several times becomes `label/0`, `label/1`, ..."""
    seeds = defaultdict(list)
    for spec in specs:
        label, path = spec.split("=", 1)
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
    robot: Robot = "AnymalD",
    seed: int = 42,
    out: Path | None = None,
) -> None:
    """Run every condition on `policies`, then print the summary tables.

    Args:
        policies: `label=path`, one per checkpoint; repeat a label for a method's seeds.
        tiles_only: `label=path` of policies that read Mixed-only groups (the RMA oracle reads `env_factors`).
        robot: The robot of the tasks, `AnymalD` or `G1`.
        seed: Evaluation seed (`oamt-eval --seed`).
        out: Results directory.
    """
    specs, tile_specs, runs = _policies(policies), _policies(tiles_only), conditions(robot)
    spelled = json.dumps(
        {"conditions": runs, "policies": [specs, tile_specs], "seed": seed}, sort_keys=True
    )
    out = out or Path("logs/mixed_benchmark") / hashlib.sha1(spelled.encode()).hexdigest()[:8]
    for name, (task, args) in runs.items():
        path = out / f"{name}.json"
        run = [*specs, *tile_specs] if name.startswith("tiles_") else specs
        if path.exists():
            done = json.loads(path.read_text())
            ran = [f"{k}={r['checkpoint']}" for k, r in done["results"].items()]
            if done["seed"] != seed or ran != run:
                raise SystemExit(f"{path} holds other policies or another seed; pass another --out")
            continue
        # gravel's scene takes superlinearly long to build, so its policies run one after another
        batch = [] if name.endswith("gravel") else ["--batch"]
        cmd = [*EVAL, task, *run, *args, *batch, "--seed", str(seed), "--output", str(path)]
        subprocess.run(cmd, check=True)
    summarize(out)


Estimate = tuple[float, float, float]  # value, 95% interval


def _estimates(out: Path, condition: str) -> dict[str, dict[str, Estimate]]:
    """Per method, its env's episode summary with bootstrap intervals, the method's seeds pooled."""
    data = json.loads((out / f"{condition}.json").read_text())
    env_class = load_env_creator(str(gym.spec(data["task"]).entry_point))
    summary = env_class.episode_log  # ty: ignore[missing-attribute]  # the suite's envs define it
    seeds: defaultdict[str, list[list[dict[str, object]]]] = defaultdict(list)
    for label, result in data["results"].items():
        seeds[label.split("/")[0]].append(result["episodes"])
    estimates = {}
    for method, groups in seeds.items():
        intervals = bootstrap_interval(summary, groups)
        values = summary([r for g in groups for r in g])
        estimates[method] = {
            k: (v, *intervals.get(k, (math.nan, math.nan))) for k, v in values.items()
        }
    return estimates


def _cell(estimate: Estimate | None, digits: int) -> str:
    if estimate is None:
        return "-"
    v, lo, hi = estimate
    return f"{v:.{digits}f} [{lo:.{digits}f},{hi:.{digits}f}]"


def _column(ests: dict[str, dict[str, Estimate]], key: str) -> dict[str, Estimate | None]:
    """Each method's estimate of `key`."""
    return {m: e.get(key) for m, e in ests.items()}


def _table(title: str, rows: dict[str, dict[str, Estimate | None]], digits: int) -> str:
    """One row per `rows` entry, one column per method."""
    cells = {row: {m: _cell(e, digits) for m, e in ests.items()} for row, ests in rows.items()}
    labels = list(next(iter(cells.values())))
    w = 2 + max(10, *map(len, labels), *(len(v) for row in cells.values() for v in row.values()))
    lines = [title, f"{'':>24}" + "".join(f"{label:>{w}}" for label in labels)]
    lines += [f"{row:>24}" + "".join(f"{v:>{w}}" for v in c.values()) for row, c in cells.items()]
    return "\n".join(lines)


def summarize(out: Path) -> None:
    """Print the summary tables and write them to `<out>/summary.txt`."""
    physx, newton = _estimates(out, "tiles_ovphysx"), _estimates(out, "tiles_newton")
    groups = sorted(
        {k.split("/")[1] for m in physx.values() for k in m},
        # terrain types, the compliant tiles by stiffness (rigid last), the slippery ones by friction, "not slippery",
        # then "all"
        key=lambda g: (
            g == "all",
            g == "not slippery",
            g.startswith("slippery"),
            g.startswith("compliant"),
            float(g.split("=")[1]) if "=" in g else math.inf,
            g,
        ),
    )
    sims = {"PhysX": physx, "Newton": newton}
    strips = {f"{k}_{g}": _estimates(out, f"{k}_{g}") for k in ("strip", "long") for g in PITS}
    course = _estimates(out, "course")
    paths = {g: _estimates(out, f"paths_{g}") for g in PITS if (out / f"paths_{g}.json").exists()}
    tracking = {
        g: _estimates(out, f"tracking_{g}") for g in PITS if (out / f"tracking_{g}.json").exists()
    }
    tables = [
        _table(
            "Mixed tiles on PhysX: fell", {g: _column(physx, f"Tiles/{g}/fell") for g in groups}, 2
        ),
        _table(
            "Mixed tiles on PhysX: lin err [m/s] (robots that did not fall)",
            {g: _column(physx, f"Tiles/{g}/lin_vel_err") for g in groups},
            3,
        ),
        _table(
            "Simulator change, all tiles: fell",
            {sim: _column(ests, "Tiles/all/fell") for sim, ests in sims.items()},
            3,
        ),
        _table(
            "Simulator change, all tiles: lin_vel_err",
            {sim: _column(ests, "Tiles/all/lin_vel_err") for sim, ests in sims.items()},
            3,
        ),
        *(
            _table(
                f"Strips: Crossing/{outcome}",
                {c: _column(ests, f"Crossing/{outcome}") for c, ests in strips.items()},
                2,
            )
            for outcome in ("crossed", "fell")
        ),
        _table(
            "Course: share of episodes ended by, pits cleared, progress [m]",
            {
                k: _column(course, f"Course/{k}")
                for k in (*COURSE_OUTCOMES, "pits_cleared", "progress_m")
            },
            2,
        ),
        *(
            _table(
                f"Arena paths: {title}", {g: _column(e, f"Path/{key}") for g, e in paths.items()}, 3
            )
            for key, title in (
                ("done", "done"),
                ("fell", "fell"),
                ("left", "left the arena"),
                ("time_ratio", "time over nominal (runs done)"),
                ("cross_track_m", "cross-track on straights [m]"),
                ("turn_cross_track_m", "cross-track on turns [m]"),
                ("yaw_drift_radps", "yaw drift on straights [rad/s]"),
            )
            if paths
        ),
        *(
            _table(
                f"Arena tracking: {title}",
                {g: _column(e, f"Tracking/{key}") for g, e in tracking.items()},
                3,
            )
            for key, title in (
                ("speed_error_mps", "planar velocity error, mean over segments [m/s]"),
                ("yaw_rate_error_radps", "size of the yaw rate error, mean over segments [rad/s]"),
                ("response_s", "response time, mean over segments [s]"),
                ("fell", "fell"),
                ("left", "left the arena"),
            )
            if tracking
        ),
    ]
    note = (
        "value [95% bootstrap interval]; a share of 0 or 1 gets a zero-width interval, though its true value can"
        " be up to 3/n from it (n episodes)"
    )
    report = "\n\n".join([note, *tables])
    (out / "summary.txt").write_text(report + "\n")
    print(report)  # noqa: T201  # experiment report


if __name__ == "__main__":
    app()
