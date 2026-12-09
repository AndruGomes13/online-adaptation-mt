"""The Mixed benchmark: every policy on the Mixed tiles, the material and long strips, and the course.

Run: `uv run experiments/mixed_benchmark.py ppo=<run>/model_1499.pt rma=<phase-2 run>/model_999.pt ...
[--tiles-only oracle=<rma phase-1 run>/model_1499.pt]`

The tiles run on PhysX (the training simulator) and on Newton (the course's and every strip's but gravel's),
which separates the simulator change from the new grounds. Each condition is one `oamt-eval` run of every policy,
in its own process, saved as `<out>/<condition>.json`; `<out>` defaults to `logs/mixed_benchmark/<hash of
conditions and policies>`, and a condition whose file exists is skipped, so a crashed run resumes. RMA checkpoints
are evaluated through an export (`oamt-eval export`), made here.
"""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import cyclopts

from oamt.strip.layout import PITS
from oamt.tasks import material_task

TILES = "Oamt-Bench-Mixed-Tiles-AnymalD"
TILE_ARGS = ["--num-envs", "800", "--episodes-per-env", "1"]
# one crossing per env, the material suite's speeds cycled over the envs
STRIP_ARGS = ["--num-envs", "12", "--episodes-per-env", "1"]
STRIP_ARGS += ["--overrides", "env.commands.base_velocity.speeds=[0.5,0.75,1.0]"]
LONG_ARGS = ["--num-envs", "4", "--episodes-per-env", "1"]


CONDITIONS: dict[str, tuple[str, list[str]]] = {
    "tiles_ovphysx": (TILES, [*TILE_ARGS, "--physics", "ovphysx"]),
    "tiles_newton": (TILES, [*TILE_ARGS, "--physics", "newton_mjwarp"]),
    **{f"strip_{g}": (material_task(g), STRIP_ARGS) for g in PITS},
    **{f"long_{g}": (material_task(g, long=True), LONG_ARGS) for g in PITS},
    "course": ("Oamt-Course-AnymalD", ["--num-envs", "8", "--episodes-per-env", "1"]),
}

app = cyclopts.App(help=__doc__)


def _policy(spec: str) -> str:
    """`label=path` as `oamt-eval` takes it; an RMA checkpoint becomes its export."""
    label, path = spec.split("=", 1)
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


@app.default
def main(policies: list[str], *, tiles_only: tuple[str, ...] = (), out: Path | None = None) -> None:
    """Run every condition on `policies`, then print the summary tables.

    Args:
        policies: `label=path`, one per policy.
        tiles_only: `label=path` of policies that read Mixed-only groups (the RMA oracle reads `env_factors`).
        out: Results directory.
    """
    specs, tile_specs = [_policy(p) for p in policies], [_policy(p) for p in tiles_only]
    spelled = json.dumps(
        {"conditions": CONDITIONS, "policies": [specs, tile_specs]}, sort_keys=True
    )
    out = out or Path("logs/mixed_benchmark") / hashlib.sha1(spelled.encode()).hexdigest()[:8]
    for name, (task, args) in CONDITIONS.items():
        path = out / f"{name}.json"
        if not path.exists():
            run = [*specs, *tile_specs] if task == TILES else specs
            cmd = [sys.executable, "-m", "oamt.cli.eval", task, *run, *args, "--output", str(path)]
            subprocess.run(cmd, check=True)
    summarize(out)


def _metrics(out: Path, condition: str) -> dict[str, dict[str, float]]:
    results = json.loads((out / f"{condition}.json").read_text())["results"]
    return {label: r["episode_metrics"] for label, r in results.items()}


def _table(title: str, rows: dict[str, dict[str, str]]) -> str:
    labels = list(next(iter(rows.values())))
    w = 2 + max(10, *map(len, labels), *(len(v) for cells in rows.values() for v in cells.values()))
    lines = [title, f"{'':>24}" + "".join(f"{label:>{w}}" for label in labels)]
    lines += [
        f"{row:>24}" + "".join(f"{v:>{w}}" for v in cells.values()) for row, cells in rows.items()
    ]
    return "\n".join(lines)


def summarize(out: Path) -> None:
    """Fall rate / lin error per tile group, the simulator change, and the strip and course outcomes."""
    physx, newton = _metrics(out, "tiles_ovphysx"), _metrics(out, "tiles_newton")
    groups = sorted(
        {k.split("/")[1] for m in physx.values() for k in m if k.startswith("Tiles/")},
        # terrain types, then the compliant tiles by stiffness (rigid last), then "all"
        key=lambda g: (
            g == "all",
            g.startswith("compliant"),
            float(g.split("=")[1]) if "=" in g else math.inf,
            g,
        ),
    )

    def tile(m: dict[str, float], group: str) -> str:
        return f"{m[f'Tiles/{group}/fell']:.2f}/{m[f'Tiles/{group}/lin_vel_err']:.3f}"

    tables = [
        _table(
            "Mixed tiles on PhysX: fell / lin err [m/s] (robots that did not fall)",
            {g: {label: tile(m, g) for label, m in physx.items()} for g in groups},
        ),
        _table(
            "Simulator change, all tiles: PhysX -> Newton",
            {
                stat: {
                    label: f"{physx[label][f'Tiles/all/{stat}']:.3f}->{newton[label][f'Tiles/all/{stat}']:.3f}"
                    for label in physx
                }
                for stat in ("fell", "lin_vel_err")
            },
        ),
    ]
    strips = [c for c in CONDITIONS if c.startswith(("strip_", "long_"))]
    strip_metrics = {c: _metrics(out, c) for c in strips}
    for outcome in ("crossed", "fell"):
        tables.append(
            _table(
                f"Strips: Crossing/{outcome}",
                {
                    c: {label: f"{m[f'Crossing/{outcome}']:.2f}" for label, m in ms.items()}
                    for c, ms in strip_metrics.items()
                },
            )
        )
    course = _metrics(out, "course")
    tables.append(
        _table(
            "Course: share of episodes ended by",
            {
                term: {label: f"{m[f'Termination/{term}']:.2f}" for label, m in course.items()}
                for term in ("done", "fell", "diverged", "time_out")
            },
        )
    )
    print("\n\n".join(tables))  # noqa: T201  # experiment report


if __name__ == "__main__":
    app()
