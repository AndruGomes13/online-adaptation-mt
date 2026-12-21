"""Export the update runs of one ground and write the benchmark manifest of their policies.

    uv run experiments/headroom/l/policies.py <ground> [--iterations 50 150 499]

Every run `logs/rsl_rl/headroom_l_<ground>/<time>_<arm>_s<seed>[_<tag>]` gives one policy per iteration, named
`l_<ground>_<arm>[_<tag>]_it<iteration>` with the learner seed as its `train_seed`; the last iteration is also tested
on the rough tiles, for what it forgot, and exported once more with the update erased. `l_start` is the controller
all of them start from, built by the same code.
"""

import os
import sys
from pathlib import Path

import cyclopts
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))
from update_export import build, write

# RMA=43 in the environment: another RMA seed as the start, everything under headroom_l_s43
RMA = os.environ.get("RMA", "")
NAME = "headroom_l" + (f"_s{RMA}" if RMA else "")
START = Path(f"logs/ck/rough/random_rma{f'_s{RMA}' if RMA else ''}/model_999.pt")
# what a policy adapted on a ground is tested on; the slab is ice of friction 0.8 (`suite.py`)
CONDITIONS = {
    "slab": ["friction_0.8", "newton_0.8"],
    "snow": ["paths_snow", "tracking_snow", "arena_snow"],
    "ice": ["paths_ice", "tracking_ice", "arena_ice"],
    "mud": ["paths_mud", "tracking_mud", "arena_mud"],
}
FORGOT = ["tiles_physx"]
app = cyclopts.App(help=__doc__)


def export(checkpoint: Path, out: Path, erase: bool = False) -> bool:
    """Write the export if it is missing; whether the update changed any parameter."""
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor = build(loaded["actor_state_dict"])
    actor.load_state_dict(loaded["start_state_dict" if erase else "actor_state_dict"])
    if not out.exists():
        write(actor, out)
    start = loaded["start_state_dict"]
    return any(not torch.equal(v, start[k]) for k, v in loaded["actor_state_dict"].items())


@app.default
def main(
    ground: str,
    *,
    iterations: tuple[int, ...] = (50, 150, 499),
    tags: tuple[str, ...] = ("",),
    manifest: str = "policies",
    robots: int = 16,
) -> None:
    """Export and list the runs whose tag is one of `tags` (the untagged ones by default) in `<manifest>.yaml`."""
    out = Path(f"logs/{NAME}/policies") / ground
    out.mkdir(parents=True, exist_ok=True)
    conditions = CONDITIONS[ground]
    start = Path(f"logs/{NAME}/policies/l_start.pt")
    if not start.exists():
        loaded = torch.load(START, map_location="cpu", weights_only=False)
        actor = build(loaded["teacher_state_dict"])
        actor.load_start(loaded)
        write(actor, start)
    common = {"robot": "AnymalD", "adapted_on": ground}
    policies: list[dict[str, object]] = [
        {
            "method": "l_start",
            "train_seed": int(RMA or 42),
            "robot": "AnymalD",
            "checkpoint": str(start),
            "arm": "none",
            "real_steps": 0,
        }
    ]
    for run in sorted(Path(f"logs/rsl_rl/{NAME}_{ground}").glob("*_s[0-9]*")):
        if ".partial." in run.name or not (run / f"model_{max(iterations)}.pt").exists():
            continue
        name = run.name.split("_", 2)[2]  # <date>_<time>_<arm>_s<seed>[_<tag>]
        arm, _, rest = name.partition("_s")
        seed, _, tag = rest.partition("_")
        if tag not in tags:
            continue
        label = f"l_{ground}_{arm}" + (f"_{tag}" if tag else "")
        for iteration in iterations:
            last = iteration == max(iterations)
            file = out / f"{name}_it{iteration}.pt"
            changed = export(run / f"model_{iteration}.pt", file)
            policies.append(
                common
                | {
                    "method": f"{label}_it{iteration}",
                    "train_seed": int(seed),
                    "checkpoint": str(file),
                    "conditions": conditions + (FORGOT if last else []),
                    "arm": arm,
                    "tag": tag,
                    "iteration": iteration,
                    "real_steps": (iteration + 1) * robots * 24,
                    "changed": changed,
                }
            )
            if last:
                erased = out / f"{name}_erased.pt"
                export(run / f"model_{iteration}.pt", erased, erase=True)
                same = torch.jit.load(str(erased)), torch.jit.load(str(start))
                torch.manual_seed(0)
                obs, history = torch.randn(256, 48), torch.randn(256, 50, 45)
                if not torch.equal(same[0](obs, history), same[1](obs, history)):
                    raise SystemExit(f"{erased}: the erased update is not the start controller")
    file = out / f"{manifest}.yaml"
    file.write_text(yaml.safe_dump(policies, sort_keys=False))
    print(f"{file}: {len(policies)} policies")  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
