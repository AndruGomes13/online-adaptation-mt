"""Add the strip (runways, pit, side walls and optionally sand or another material) to a scene config."""

from __future__ import annotations

from typing import Literal

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg

from oamt.sand.mpm import SandCfg, add_sand, kinematic_box_cfg
from oamt.strip.layout import StripLayout
from oamt.strip.materials import (
    BoardsCfg,
    GravelCfg,
    SeesawCfg,
    SnowCfg,
    WorldHook,
    boards_hook,
    gravel_cfg,
    seesaw_hook,
    snow_hook,
)

GROUND_PRIMS = r"/World/envs/env_.*/Ground.*"  # prim path regex of every rigid box of the strip

Ground = Literal["flat", "pit", "sand", "gravel", "balance_boards", "seesaw", "snow"]
"""The pit flush with the runways (`flat`, and under the `seesaw`), sunken and empty, or sunken and
filled with a material."""
FLUSH = ("flat", "seesaw")
MATERIALS = ("gravel", "balance_boards", "snow")  # fill a straight-walled pit
NEWTON_ONLY = ("balance_boards", "seesaw", "snow")  # built by Newton world hooks
HINGED = ("balance_boards", "seesaw")


def strip_sand_cfg(layout: StripLayout, **kwargs: float) -> SandCfg:
    """Sand filling the pit of `layout`; `kwargs` set the other `SandCfg` fields."""
    return SandCfg(*layout.sand_region(), **kwargs)


def add_strip(
    scene_cfg: InteractiveSceneCfg,
    sim_cfg: SimulationCfg,
    layout: StripLayout,
    sand: SandCfg,
    ground: Ground,
    coupled_bodies: list[str],
) -> None:
    """Add the rigid boxes as `scene_cfg.ground_<name>` and the `sand` or `gravel` as `scene_cfg.<ground>`.

    The Newton-only materials come from `world_hooks` instead.

    `sand` also sets the contact margin of the rigid boxes, so all grounds share the same contacts.
    `coupled_bodies` lists the scene's other rigid bodies (the robot) for the sand coupling.
    """
    if ground in MATERIALS and (layout.ramp_length or layout.side_ramp_length):
        raise ValueError(f"{ground} fills a straight-walled pit: set the ramp lengths to 0")
    for box in layout.boxes(sunken=ground not in FLUSH):
        prim = "Ground" + box.name.title().replace("_", "")
        setattr(
            scene_cfg,
            f"ground_{box.name}",
            kinematic_box_cfg(
                f"{{ENV_REGEX_NS}}/{prim}", box.size, box.center, sand, rot=box.quat_xyzw
            ),
        )
    if ground == "sand":
        add_sand(
            scene_cfg,
            sim_cfg,
            sand,
            [*coupled_bodies, GROUND_PRIMS],
            particle_mask=layout.above_floor,
        )
    if ground == "gravel":
        setattr(scene_cfg, "gravel", gravel_cfg(layout, GravelCfg()))  # noqa: B010  # not a declared field


def world_hooks(ground: Ground, layout: StripLayout) -> list[WorldHook]:
    """Newton world-builder hooks that add the `ground`'s material; register them while the env is built."""
    if ground == "balance_boards":
        return [boards_hook(layout, BoardsCfg())]
    if ground == "seesaw":
        return [seesaw_hook(layout, SeesawCfg())]
    if ground == "snow":
        return [snow_hook(layout, SnowCfg())]
    return []
