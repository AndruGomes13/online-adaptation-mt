"""Strip crossings of locomotion policies: outcomes and metrics per commanded speed.

`run` walks a policy across a runway -> pit -> runway strip (no pit, an empty one, or one holding a ground) and
reports crossing outcomes; the experiments (`experiments/`) run their conditions through it. The strip is the
registered task `Oamt-Strip-AnymalD`, so it also runs under `oamt-eval` and `oamt-play`; this CLI only sets its
conditions and tabulates the crossings. `--task` also takes the policy's training task, whose policy then walks
the strip.
"""

import json
import math
import subprocess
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
from oamt.cli._rsl_rl import check_overrides, create_rsl_rl_runner  # noqa: E402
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
    physics: str | None = None,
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
    other than a strip task puts its own observations, actions and agent on the strip. `physics` names a backend
    preset, e.g. `ovphysx`; without it the task's own runs.
    """
    env_task = strip_task(task)
    # Explicit overrides: with None the resolver parses sys.argv, which holds cyclopts options.
    env_cfg, agent_cfg = resolve_task_config(
        env_task,
        "rsl_rl_cfg_entry_point",
        overrides=[*([f"physics={physics}"] if physics is not None else []), *overrides],
    )
    check_overrides(env_cfg, agent_cfg, overrides)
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
        curve_x = cast("StripEnv", env.unwrapped).tracker.curve_x.tolist()
        for b, start in enumerate(range(0, len(crossing_speeds), batch)):
            chunk = crossing_speeds[start : start + batch]
            # the last batch fills its spare envs with copies, then drops them
            pad = batch - len(chunk)
            records += _run_crossings(env, policy, chunk + chunk[-1:] * pad, seed + b)[: len(chunk)]
        env.close()

    rows = aggregate(records)
    # the other steady_* metrics are in the JSON
    shown = [m for m in METRICS if not m.startswith("steady_")] + [
        "steady_reached",
        "steady_speed_error_mps",
    ]
    columns = ["speed", *(f"{o}_rate" for o in OUTCOMES), *shown]
    widths = [max(12, len(c)) for c in columns]
    print("  ".join(f"{c:>{w}}" for c, w in zip(columns, widths, strict=True)))  # noqa: T201  # CLI report
    for row in rows:
        print("  ".join(f"{row[c]:>{w}.3f}" for c, w in zip(columns, widths, strict=True)))  # noqa: T201
    result = {
        "checkpoint": str(checkpoint.resolve()),
        "task": task,
        "physics": physics,
        "strip": to_dict(strip),
        "speeds": list(speeds),
        "repeats": repeats,
        "seed": seed,
        "commit": _commit(),
        "created": datetime.now().isoformat(timespec="seconds"),
        "speed_error_curve_x_m": curve_x,
        "aggregate": rows,
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # undefined metrics: NaN -> null
    strict = json.loads(json.dumps(result), parse_constant=lambda _: None)
    output.write_text(json.dumps(strict, indent=2, allow_nan=False))


def _commit() -> str:
    """The checked-out commit, `-dirty` with uncommitted changes."""
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40"]
    done = subprocess.run(
        git, cwd=Path(__file__).parent, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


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


if __name__ == "__main__":
    app()
