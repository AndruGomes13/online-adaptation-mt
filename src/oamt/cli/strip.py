"""Strip crossings of locomotion policies: outcomes and metrics per commanded speed.

`run` walks a policy across a runway -> pit -> runway strip (no pit, an empty one, or one holding a ground) and
reports crossing outcomes; `suite` runs the benchmark's fixed strip conditions, `materials` one per ground. The strip
is the registered task `Oamt-Strip-AnymalD`, so it also runs under `oamt-eval` and `oamt-play`; this CLI only sets
its conditions and tabulates the crossings. `--task` also takes the policy's training task, whose policy then walks
the strip.
"""

import json
import math
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast

import cyclopts
import torch
import warp as wp
from tensordict import TensorDict

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils import to_dict  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli._rsl_rl import create_rsl_rl_runner  # noqa: E402
from oamt.strip.env import StripEnvCfg, strip_task  # noqa: E402
from oamt.strip.metrics import METRICS, OUTCOMES, aggregate  # noqa: E402

if TYPE_CHECKING:  # only named in a cast; the env class loads with the task
    from oamt.strip.crossing_env import StripEnv

app = cyclopts.App(help=__doc__)

STRIP_TASK = "Oamt-Strip-AnymalD"


@app.command
def run(
    checkpoint: Path,
    output: Path,
    *,
    task: str = STRIP_TASK,
    physics: str = "newton_mjwarp",
    speeds: Annotated[tuple[float, ...], cyclopts.Parameter(consume_multiple=True)] = (
        0.25,
        0.5,
        0.75,
        1.0,
    ),
    repeats: int = 4,
    num_envs: int = 16,
    seed: int = 42,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Walk `checkpoint` across the strip at each speed `repeats` times and write the outcomes to `output`.

    The strip and its ground are the task's config: set them with `--overrides env.strip.<field>=<value>` (repeat
    the flag), e.g. `env.strip.ground=sand`. Crossings run in batches of up to `num_envs` parallel envs. A `task`
    other than a strip task puts its own observations, actions and agent on the strip.
    """
    env_task = strip_task(task)
    # Explicit overrides: with None the resolver parses sys.argv, which holds cyclopts options.
    env_cfg, agent_cfg = resolve_task_config(
        env_task, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}", *overrides]
    )
    strip = cast(StripEnvCfg, env_cfg).strip
    crossing_speeds = [speed for speed in speeds for _ in range(repeats)]
    batch = min(num_envs, len(crossing_speeds))
    agent_cfg = cast(
        RslRlOnPolicyRunnerCfg, handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    )
    env_cfg.scene.num_envs = batch
    env_cfg.seed = seed
    env_cfg.sim.device = device
    agent_cfg.device = device  # the runner is built on this; keep it with the env
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(env_task, cfg=env_cfg).unwrapped),
            clip_actions=agent_cfg.clip_actions,
        )
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device)
        records: list[dict[str, object]] = []
        for b, start in enumerate(range(0, len(crossing_speeds), batch)):
            chunk = crossing_speeds[start : start + batch]
            # the last batch fills its spare envs with copies, then drops them
            pad = batch - len(chunk)
            records += _run_crossings(env, policy, chunk + chunk[-1:] * pad, seed + b)[: len(chunk)]
        env.close()

    rows = aggregate(records)
    columns = ["speed", *(f"{o}_rate" for o in OUTCOMES), *METRICS]
    widths = [max(12, len(c)) for c in columns]
    print("  ".join(f"{c:>{w}}" for c, w in zip(columns, widths, strict=True)))  # noqa: T201  # CLI report
    for row in rows:
        print("  ".join(f"{row[c]:>{w}.3f}" for c, w in zip(columns, widths, strict=True)))  # noqa: T201
    result = {
        "checkpoint": str(checkpoint.resolve()),
        "task": task,
        "physics": physics,
        "strip": {k: v for k, v in to_dict(strip).items() if k != "speeds"},
        "speeds": list(speeds),
        "repeats": repeats,
        "seed": seed,
        "created": datetime.now().isoformat(timespec="seconds"),
        "aggregate": rows,
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # undefined metrics: NaN -> null
    strict = json.loads(json.dumps(result), parse_constant=lambda _: None)
    output.write_text(json.dumps(strict, indent=2, allow_nan=False))


def _run_crossings(
    env: RslRlVecEnvWrapper,
    policy: Callable[[TensorDict], torch.Tensor],
    speeds: list[float],
    seed: int,
) -> list[dict[str, object]]:
    """One crossing per env from a full reset: the first crossing each env finishes, in env order."""
    base = cast("StripEnv", env.unwrapped)
    base.command.set_speeds(speeds)
    base.reset(seed=seed)  # samples the commands with the new speeds and starts every crossing
    obs = env.get_observations()
    first: dict[int, dict[str, object]] = {}
    steps = math.ceil(base.cfg.strip.max_time / base.step_dt) + 1
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, _, extras = env.step(policy(obs))
            for crossing in extras.get("crossings", []):
                first.setdefault(cast(int, crossing["env"]), crossing)
            if len(first) == len(speeds):
                break
    return [{k: v for k, v in first[i].items() if k != "env"} for i in range(len(speeds))]


# v2: the fall height is measured from the pit floor and the strip runs under the rough task's Newton preset
# (pyramidal cone, impratio 1), so v1 results from the old repo are not comparable.
SUITE_VERSION = 2
# Every setting is spelled out so a change of the defaults does not change the suite; change the conditions
# only together with SUITE_VERSION so results stay comparable across methods.
SUITE_COMMON = [
    "--speeds", "0.25", "0.5", "0.75", "1.0", "--physics", "newton_mjwarp",
    "--repeats", "4", "--seed", "42",
    *(f"--overrides=env.strip.{field}={value}" for field, value in (
        ("pit_length", 2.0), ("pit_width", 1.2), ("ramp_length", 0.3), ("side_ramp_length", 0.0),
        ("spawn_gap", 1.5), ("finish_margin", 0.5), ("max_time", 30.0), ("elevated", False),
    )),
]  # fmt: skip
SUITE = {
    "flat": ["--num-envs", "16", "--overrides=env.strip.ground=flat", "--overrides=env.strip.pit_depth=0.1"],
    # one sand condition keeps a run near an hour (a sand crossing takes up to ~5 min): deep, firm sand
    "firm_20cm": [
        "--num-envs", "1", "--overrides=env.strip.ground=firm_sand", "--overrides=env.strip.pit_depth=0.2"
    ],
}  # fmt: skip


# The material strip: fast grounds (no MPM) in a 2 m x 2 m pit, straight-walled except for the water's ramps.
MATERIALS_VERSION = 1
MATERIALS_COMMON = [
    "--speeds", "0.25", "0.5", "0.75", "1.0", "--repeats", "4", "--seed", "42", "--num-envs", "16",
    *(f"--overrides=env.strip.{field}={value}" for field, value in (
        ("pit_length", 2.0), ("pit_width", 2.0), ("side_ramp_length", 0.0),
        ("spawn_gap", 1.5), ("finish_margin", 0.5), ("max_time", 30.0), ("elevated", False),
    )),
]  # fmt: skip


def _material(
    ground: str, depth: float, physics: str = "newton_mjwarp", ramp: float = 0.0
) -> list[str]:
    strip = {"ground": ground, "pit_depth": depth, "ramp_length": ramp}
    return ["--physics", physics, *(f"--overrides=env.strip.{k}={v}" for k, v in strip.items())]


MATERIALS = {
    "flat": _material("flat", 0.10),
    "gravel": _material("gravel", 0.05, physics="ovphysx"),  # a stone deep
    "foam": _material("foam", 0.10),
    "memory_foam": _material("memory_foam", 0.10),
    "ice": _material("ice", 0.10),
    "water": _material("water", 0.20, ramp=0.6),
    "snow": _material("snow", 0.25),
    "mud": _material("mud", 0.15),
}


@app.command
def suite(
    checkpoint: Path,
    label: str,
    *,
    task: str = STRIP_TASK,
    out_root: Path = Path("logs/strip_suite"),
) -> None:
    """Run `checkpoint` through every suite condition into `<out_root>/v<SUITE_VERSION>/<label>/`.

    Each condition runs `run` in its own process (one simulation per process); a condition whose result file
    exists is skipped, so a re-run resumes after a crash.
    """
    _run_suite(checkpoint, task, out_root / f"v{SUITE_VERSION}" / label, SUITE_COMMON, SUITE)


@app.command
def materials(
    checkpoint: Path,
    label: str,
    *,
    task: str = STRIP_TASK,
    out_root: Path = Path("logs/material_suite"),
) -> None:
    """Run `checkpoint` across every ground of the material strip into `<out_root>/v<MATERIALS_VERSION>/<label>/`.

    Like `suite`: one process per ground, resumable.
    """
    out_dir = out_root / f"v{MATERIALS_VERSION}" / label
    _run_suite(checkpoint, task, out_dir, MATERIALS_COMMON, MATERIALS)


def _run_suite(
    checkpoint: Path, task: str, out_dir: Path, common: list[str], conditions: dict[str, list[str]]
) -> None:
    summary = {}
    for condition, args in conditions.items():
        out = out_dir / f"{condition}.json"
        if not out.exists():
            cmd = [sys.executable, "-m", "oamt.cli.strip", "run", str(checkpoint), str(out)]
            subprocess.run([*cmd, "--task", task, *common, *args], check=True)
        rows = json.loads(out.read_text())["aggregate"]
        summary[condition] = {
            k: sum(r[k] for r in rows) / len(rows) for k in ("crossed_rate", "fell_rate")
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for condition, rates in summary.items():
        line = (
            f"{condition:>14}  crossed {rates['crossed_rate']:.2f}  fell {rates['fell_rate']:.2f}"
        )
        print(line)  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
