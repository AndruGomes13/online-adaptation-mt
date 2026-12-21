"""The loop on a ground it was not designed on: deep sand, as particles (`oamt.grounds.sand`) in a smaller arena.

    python experiments/isaac_lotf/sand.py adapt sand <model_1499.pt> <out> --num-envs 1 --readings shifted --height feet
    python experiments/isaac_lotf/sand.py score <model.pt> <out.json> --num-envs 6 --batches 4 --seed 100

It only adds the arena: `adapt.py` and the rest are what they are on the other grounds. A few envs fill a GPU, so
`adapt`'s own scores are rough; `score` runs a policy for more episodes.
"""

import dataclasses
import functools
import json
from pathlib import Path

from oamt.strip.layout import PITS

PITS["sand"] = (0.15, 0.0)  # before `oamt.tasks` registers an arena for each

import adapt  # noqa: E402
import arena  # noqa: E402
import cyclopts  # noqa: E402
import torch  # noqa: E402
import train  # noqa: E402
from frozen import load  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.managers import TerminationTermCfg  # noqa: E402
from sensors import Sensors  # noqa: E402
from sim import Sim  # noqa: E402

import oamt.arena.env as arena_task  # noqa: E402
from oamt.cli.eval import task_cfgs  # noqa: E402
from oamt.sand.mdp import sand_blew_up  # noqa: E402
from oamt.strip.scene import GROUNDS  # noqa: E402

SIZE = 4.0  # [m] of the arena; 6 m on the other grounds
# [m] 2 cm on the strip; 0.8 million particles per env so
GROUNDS["sand"] = dataclasses.replace(GROUNDS["sand"], voxel_size=0.03)  # ty: ignore[unknown-argument]

app = cyclopts.App()
app.command(adapt.main, name="adapt")

_arena_env_cfg = arena_task.arena_env_cfg


def sand_arena_cfg(*args: str, **kwargs: str) -> arena_task.Arena:
    cfg = _arena_env_cfg(*args, **kwargs)
    cfg.arena.size = SIZE
    cfg.terminations.sand = TerminationTermCfg(func=sand_blew_up, time_out=True)
    return cfg


arena_task.arena_env_cfg = sand_arena_cfg
train.ArenaCfg = functools.partial(train.ArenaCfg, size=SIZE)


@app.command
def score(policy: Path, out: Path, *, num_envs: int = 8, batches: int = 6, seed: int = 100) -> None:
    """Score a policy on the sand over `batches` of one episode per env, with the noisy, late readings."""
    device, scene = "cuda:0", out.with_suffix(".xml").resolve()
    override = f"env.sim.physics.solver_cfg.save_to_mjcf={scene}"
    cfg, _ = task_cfgs(arena.task("sand"), None, device, (override,))
    rows = []
    with launch_simulation(cfg, {"device": device}):
        env = arena.make_env("sand", cfg, num_envs)
        actor, sim = load(env, str(policy), device), Sim(scene, device)
        for i in range(batches):
            row = arena.evaluate(env, sim, actor, Sensors(1, slow=True, legs=sim), seed + i)
            blown = env.unwrapped.termination_manager.get_term("sand")
            rows.append(row | {"sand_blew_up": int(blown.sum())})
            print(json.dumps(rows[-1]), flush=True)  # noqa: T201
            out.write_text(json.dumps(rows, indent=1))
        env.close()
    targets = torch.tensor([row["targets"] for row in rows])
    print(f"{targets.mean():.2f} +- {targets.std() / len(rows) ** 0.5:.2f} targets")  # noqa: T201


if __name__ == "__main__":
    app()
