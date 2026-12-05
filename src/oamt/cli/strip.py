"""Strip crossings of locomotion policies: outcomes and metrics per commanded speed.

`run` walks a policy across a runway -> pit -> runway strip (rigid, empty or sand-filled pit) and reports crossing
outcomes; `suite` runs the fixed strip conditions of the benchmark. The strip is the registered task `Oamt-Strip-AnymalD`, so it also runs under `oamt-eval` and `oamt-play`; this CLI
only sets its conditions and tabulates the crossings.
"""

import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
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
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli._rsl_rl import create_rsl_rl_runner  # noqa: E402
from oamt.sand.mpm import SandCfg  # noqa: E402
from oamt.strip.env import StripEnvCfg  # noqa: E402
from oamt.strip.metrics import METRICS, OUTCOMES, aggregate  # noqa: E402
from oamt.strip.scene import Ground  # noqa: E402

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
    ground: Ground = "flat",
    physics: str = "newton_mjwarp",
    pit_length: float = 2.0,
    pit_width: float = 1.2,
    pit_depth: float = 0.10,
    ramp_length: float = 0.3,
    side_ramp_length: float = 0.0,
    spawn_gap: float = 1.5,
    finish_margin: float = 0.5,
    friction: float = SandCfg.friction,
    density: float = SandCfg.density,
    voxel_size: float = SandCfg.voxel_size,
    speeds: Annotated[tuple[float, ...], cyclopts.Parameter(consume_multiple=True)] = (
        0.25,
        0.5,
        0.75,
        1.0,
    ),
    repeats: int = 4,
    max_time: float = 30.0,
    num_envs: int = 16,
    seed: int = 42,
    device: str = "cuda:0",
) -> None:
    """Walk `checkpoint` across the strip at each speed `repeats` times and write the outcomes to `output`.

    Crossings run in batches of up to `num_envs` parallel envs. With sand, envs share one MPM grid, so a blow-up
    in one grows the grid until the GPU runs out of memory: run sand crossings with `--num-envs 1`.
    """
    crossing_speeds = [speed for speed in speeds for _ in range(repeats)]
    batch = min(num_envs, len(crossing_speeds))
    # Explicit overrides: with None the resolver parses sys.argv, which holds cyclopts options.
    env_cfg, agent_cfg = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=[f"physics={physics}"]
    )
    env_cfg = cast(StripEnvCfg, env_cfg)
    strip = env_cfg.strip
    strip.ground, strip.max_time = ground, max_time
    strip.pit_length, strip.pit_width, strip.pit_depth = pit_length, pit_width, pit_depth
    strip.ramp_length, strip.side_ramp_length = ramp_length, side_ramp_length
    strip.spawn_gap, strip.finish_margin = spawn_gap, finish_margin
    strip.sand_friction, strip.sand_density, strip.sand_voxel_size = friction, density, voxel_size
    agent_cfg = cast(
        RslRlOnPolicyRunnerCfg, handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    )
    env_cfg.scene.num_envs = batch
    env_cfg.seed = seed
    env_cfg.sim.device = device
    agent_cfg.device = device  # the runner is built on this; keep it with the env
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg).unwrapped),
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
        layout = cast("StripEnv", env.unwrapped).layout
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
        "ground": ground,
        "layout": asdict(layout),
        "sand": asdict(strip.sand(layout)) if ground == "sand" else None,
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
    base.crossings.clear()
    obs = env.get_observations()
    first: dict[int, dict[str, object]] = {}
    steps = math.ceil(base.cfg.strip.max_time / base.step_dt) + 1
    with torch.inference_mode():
        for _ in range(steps):
            obs, *_ = env.step(policy(obs))
            for crossing in base.crossings:
                first.setdefault(cast(int, crossing.pop("env")), crossing)
            base.crossings.clear()
            if len(first) == len(speeds):
                break
    return [first[i] for i in range(len(speeds))]


# v2: the fall height is measured from the pit floor and the strip runs under the rough task's Newton preset
# (pyramidal cone, impratio 1), so v1 results from the old repo are not comparable.
SUITE_VERSION = 2
# Every setting is spelled out so a change of the `run` defaults does not change the suite; change the
# conditions only together with SUITE_VERSION so results stay comparable across methods.
SUITE_COMMON = [
    "--pit-length", "2.0", "--pit-width", "1.2", "--ramp-length", "0.3", "--side-ramp-length", "0.0",
    "--density", "1600", "--voxel-size", "0.02", "--speeds", "0.25", "0.5", "0.75", "1.0",
    "--spawn-gap", "1.5", "--finish-margin", "0.5", "--physics", "newton_mjwarp",
    "--repeats", "4", "--max-time", "30", "--seed", "42",
]  # fmt: skip
SUITE = {
    "flat": ["--ground", "flat", "--num-envs", "16", "--pit-depth", "0.10", "--friction", "0.6"],
    # one sand condition keeps a run near an hour (a sand crossing takes up to ~5 min): deep, firm sand
    "firm_20cm": ["--ground", "sand", "--num-envs", "1", "--pit-depth", "0.20", "--friction", "0.9"],
}  # fmt: skip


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
    out_dir = out_root / f"v{SUITE_VERSION}" / label
    summary = {}
    for condition, args in SUITE.items():
        out = out_dir / f"{condition}.json"
        if not out.exists():
            cmd = [sys.executable, "-m", "oamt.cli.strip", "run", str(checkpoint), str(out)]
            subprocess.run([*cmd, "--task", task, *SUITE_COMMON, *args], check=True)
        rows = json.loads(out.read_text())["aggregate"]
        summary[condition] = {
            k: sum(r[k] for r in rows) / len(rows) for k in ("crossed_rate", "fell_rate")
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for condition, rates in summary.items():
        line = (
            f"{condition:>12}  crossed {rates['crossed_rate']:.2f}  fell {rates['fell_rate']:.2f}"
        )
        print(line)  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
