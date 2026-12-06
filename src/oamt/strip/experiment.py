"""Running an experiment: named strip conditions, each one `oamt-strip run` in its own process.

Results go to `logs/<experiment>/<hash of its conditions>/<label>/<condition>.json`: changed conditions start a new
folder, so results compare only within one. A condition whose result exists is skipped, so a re-run resumes after a
crash. The grounds themselves (a sand's friction, say) are the code's: after changing one, run under a new label.
"""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cyclopts


@dataclass(frozen=True)
class Condition:
    """One `oamt-strip run`: its protocol and the `env.strip` fields it sets, all spelled out."""

    speeds: tuple[float, ...]
    repeats: int
    seed: int
    num_envs: int
    physics: str
    strip: dict[str, float | bool | str]

    def args(self) -> list[str]:
        options = {"repeats": self.repeats, "seed": self.seed, "num-envs": self.num_envs}
        return [
            *("--speeds", *map(str, self.speeds), f"--physics={self.physics}"),
            *(f"--{option}={value}" for option, value in options.items()),
            *(f"--overrides=env.strip.{field}={value}" for field, value in self.strip.items()),
        ]


def run_experiment(name: str, conditions: dict[str, Condition]) -> None:
    """The command line of experiment `name`: `<checkpoint> <label> [--task <task>]`."""
    app = cyclopts.App()

    @app.default
    def main(checkpoint: Path, label: str, *, task: str | None = None) -> None:
        """Run `checkpoint` through every condition; `task` as `oamt-strip run` takes it."""
        spelled = json.dumps({k: asdict(c) for k, c in conditions.items()}, sort_keys=True)
        out_dir = Path("logs") / name / hashlib.sha1(spelled.encode()).hexdigest()[:8] / label
        task_args = [] if task is None else ["--task", task]
        for condition, cfg in conditions.items():
            out = out_dir / f"{condition}.json"
            if not out.exists():
                cmd = [sys.executable, "-m", "oamt.cli.strip", "run", str(checkpoint), str(out)]
                subprocess.run([*cmd, *cfg.args(), *task_args], check=True)

    app()
