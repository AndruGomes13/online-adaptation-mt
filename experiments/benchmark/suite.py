"""What the benchmark runs: its conditions, each one task with fixed `oamt-eval` arguments.

Add a condition here and it's run, loaded and plotted like the others.
"""

from dataclasses import dataclass

from oamt.strip.layout import MATERIAL_STRIP, PITS
from oamt.tasks import arena_task, material_task

# NOTE: raise this when the physics, an env or a condition changes what a policy scores. Results go to a folder per
# version, so old and new ones never end up in one plot.
VERSION = 3


# of the rigid slab: from ice's (below what the training randomizes, 0.3 to 1.2) to dry ground's
FRICTIONS = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
# the slippery slabs on Newton too, whose sliding contact is less exact: a check of the other grounds' simulator
NEWTON_FRICTIONS = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8)  # 0.8: where track L trains its slab update
PUSHED_FRICTIONS = (0.2, 0.4, 0.8)
PUSH = 1.0  # [m/s] largest push in x and in y, every `oamt.arena.env.PUSH_INTERVAL`; the training's are up to 0.5


@dataclass(frozen=True)
class Condition:
    family: str  # conditions of one family measure the same things, on different grounds
    ground: str
    task: str
    args: tuple[str, ...] = ()  # of `oamt-eval`; without `--num-envs` the task's own number runs
    episodes_per_env: int = 1
    friction: float | None = None  # of a rigid slab; None on the other grounds


def overrides(**fields: object) -> tuple[str, ...]:
    """`env.strip.<field>=<value>` overrides."""
    return tuple(f"--overrides=env.strip.{k}={v}" for k, v in fields.items())


def conditions(robot: str) -> dict[str, Condition]:
    """Every condition by name, for `robot` (`AnymalD` or `G1`)."""
    tiles, blocks = f"Oamt-RoughTiles-{robot}", f"Oamt-BlockTiles-{robot}"
    strip = f"Oamt-Strip-{robot}"
    speeds = "--overrides=env.commands.base_velocity.speeds="
    # 32 crossings at each of 3 speeds
    short = ("--num-envs=96", f"{speeds}[0.5,0.75,1.0]")
    runs = {
        # the baseline: the rough terrain the policies train on, on both simulators
        "tiles_physx": Condition("tiles", "rough", tiles, ("--physics=ovphysx",)),
        "tiles_newton": Condition("tiles", "rough", tiles, ("--physics=newton_mjwarp",)),
        # flat blocks of every stiffness and friction
        "blocks_physx": Condition("tiles", "blocks", blocks, ("--physics=ovphysx",)),
        "blocks_newton": Condition("tiles", "blocks", blocks, ("--physics=newton_mjwarp",)),
        "course": Condition("course", "mixed", f"Oamt-Course-{robot}", ("--num-envs=64",)),
        "strip_flat": Condition(
            "strip", "flat", strip, (*short, *overrides(**MATERIAL_STRIP, ground="flat"))
        ),
    }
    # without gravel: it tells little for its run time, about 20 min per arena eval against 1 min
    for g in (g for g in PITS if g != "gravel"):
        arena = f"Oamt-Arena-{g.title().replace('_', '')}-{robot}"
        long = material_task(g, long=True, robot=robot)
        runs |= {
            f"strip_{g}": Condition("strip", g, material_task(g, robot=robot), short),
            f"long_{g}": Condition("long", g, long, ("--num-envs=64",)),
            f"arena_{g}": Condition("arena", g, arena),
            f"paths_{g}": Condition("paths", g, arena_task("Paths", g, robot)),
            f"tracking_{g}": Condition("tracking", g, arena_task("Tracking", g, robot)),
        }
    # the tracking test on a rigid slab of one friction, 12 runs of each command profile: on PhysX, where the policies
    # trained, without and with pushes, and on Newton
    slab = arena_task("Tracking", "ice", robot)
    for mu in FRICTIONS:
        newton = (f"--overrides=env.arena.friction={mu}",)
        physx = (*newton, "--physics=ovphysx")
        runs[f"friction_{mu}"] = Condition("friction", "slab", slab, physx, 2, mu)
        if mu in PUSHED_FRICTIONS:
            pushed = (*physx, f"--overrides=env.arena.push={PUSH}")
            runs[f"pushed_{mu}"] = Condition("pushed", "slab", slab, pushed, 2, mu)
        if mu in NEWTON_FRICTIONS:
            runs[f"newton_{mu}"] = Condition("newton", "slab", slab, newton, 2, mu)
    runs |= {
        # last, as MPM sand is by far the slowest, about 40 min: 8 crossings, 2 at a time
        "strip_sand": Condition(
            "sand",  # not "strip": slower and in a narrower pit than the other grounds
            "sand",
            strip,
            (
                "--num-envs=2",
                f"{speeds}[0.5]",
                *overrides(ground="sand", pit_depth=0.2, max_time=15),
            ),
            episodes_per_env=4,
        ),
    }
    return runs
