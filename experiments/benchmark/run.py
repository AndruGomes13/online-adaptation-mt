"""Run the benchmark: every policy of a manifest through every condition of `suite.py`.

Run: `uv run experiments/benchmark/run.py policies.yaml [--only 'arena_*'] [--dry-run]`

Each (condition, policy) pair is one `oamt-eval` process and one file, `<out>/v<VERSION>/<condition>/<policy>.json`.
A pair whose file exists isn't run again, so a run resumes after a crash and a new policy runs alone; the file only
gets the manifest's current fields. A failed pair doesn't stop the others. To use several GPUs, start one run per GPU
with a different `--only`.
"""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from fnmatch import fnmatch
from itertools import product
from pathlib import Path
from typing import cast

import cyclopts
import yaml
from suite import VERSION, Condition, conditions

EVAL = [sys.executable, "-m", "oamt.cli.eval"]
app = cyclopts.App(help=__doc__)


def load_policies(manifest: Path) -> list[dict[str, object]]:
    """The manifest's policies (see `policies.example.yaml`), each with its checkpoint's hash."""
    policies = yaml.safe_load(manifest.read_text())
    for policy in policies:
        path = Path(policy["checkpoint"]).expanduser().resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
        policy |= {"checkpoint": str(path), "checkpoint_hash": digest}
    return policies


def runnable(checkpoint: Path) -> Path:
    """`checkpoint`, or an RMA run's TorchScript export (written if missing or older): `oamt-eval` can't build it.

    A policy without its run's config next to it is a TorchScript one already.
    """
    run = checkpoint.parent
    config = run / "params" / "agent.yaml"
    if not config.exists() or "oamt.rma" not in config.read_text():
        return checkpoint
    exported = run / "exported" / checkpoint.name
    if not exported.exists() or exported.stat().st_mtime < checkpoint.stat().st_mtime:
        subprocess.run([*EVAL, "export", str(checkpoint)], check=True)
    return exported


def save(result: dict[str, object], path: Path) -> None:
    raw = path.with_suffix(".tmp")
    raw.write_text(json.dumps(result, indent=1))
    raw.rename(path)  # only complete results get the final name


def refresh(name: str, condition: Condition, policy: dict[str, object], path: Path) -> None:
    """Give an existing result the current fields of its condition and policy; stop if it ran with other arguments."""
    result = json.loads(path.read_text())
    ran = result["condition"]
    if (ran["task"], tuple(ran["args"]), ran["episodes_per_env"]) != (
        condition.task,
        condition.args,
        condition.episodes_per_env,
    ):
        raise SystemExit(f"{path} ran with other arguments: raise VERSION in suite.py or delete it")
    save(result | {"condition": {"name": name, **asdict(condition)}, "policy": policy}, path)


def evaluate(
    name: str, condition: Condition, policy: dict[str, object], seed: int, path: Path
) -> None:
    """Run one pair and write its result with the condition's and the policy's fields."""
    raw = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = runnable(Path(str(policy["checkpoint"])))
    command = [*EVAL, condition.task, f"policy={checkpoint}", *condition.args]
    command += [f"--episodes-per-env={condition.episodes_per_env}"]
    command += [f"--seed={seed}", f"--output={raw}"]
    subprocess.run(command, check=True)
    evaluation = json.loads(raw.read_text())
    summary = evaluation.pop("results")["policy"]
    episodes = summary.pop("episodes")
    result = {
        "condition": {"name": name, **asdict(condition)},
        "policy": policy,
        "eval": evaluation,
        "summary": summary,
        "episodes": episodes,
    }
    save(result, path)


@app.default
def main(
    manifest: Path,
    *,
    only: str = "*",
    seed: int = 42,
    out: Path = Path("logs/benchmark"),
    dry_run: bool = False,
) -> None:
    """Run every missing (condition, policy) pair.

    Args:
        manifest: YAML list of policies.
        only: Run the conditions whose name matches this pattern, e.g. `arena_*`.
        seed: Evaluation seed.
        out: Results directory.
        dry_run: Print the missing pairs and stop.
    """
    policies = load_policies(manifest)
    suites = {robot: conditions(robot) for robot in ("AnymalD", "G1")}  # the same names for both
    if not any(fnmatch(name, only) for name in suites["AnymalD"]):
        raise SystemExit(f"no condition matches {only}")
    failed = []
    for name, policy in product(suites["AnymalD"], policies):
        patterns = cast(list[str], policy.get("conditions", ["*"]))
        label = f"{policy['method']}-s{policy['train_seed']}-{policy['checkpoint_hash']}-e{seed}"
        path = out / f"v{VERSION}" / name / f"{label}.json"
        if not fnmatch(name, only) or not any(fnmatch(name, str(p)) for p in patterns):
            continue
        condition = suites[str(policy["robot"])][name]
        if path.exists():
            if not dry_run:
                refresh(name, condition, policy, path)
            continue
        print(f"=== {name}: {label}", flush=True)  # noqa: T201  # progress
        if dry_run:
            continue
        try:
            evaluate(name, condition, policy, seed, path)
        except (subprocess.CalledProcessError, OSError) as error:
            print(f"FAILED {name}: {label}: {error}", flush=True)  # noqa: T201
            failed.append(f"{name}: {label}")
    if failed:
        raise SystemExit("failed:\n" + "\n".join(failed))


if __name__ == "__main__":
    app()
