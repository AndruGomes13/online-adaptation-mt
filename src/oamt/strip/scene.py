"""Add the strip (runways, pit, side walls and optionally sand or another material) to a scene config."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg

from oamt.sand.mpm import SandCfg, add_sand, kinematic_box_cfg
from oamt.strip.layout import StripLayout
from oamt.strip.materials import (
    MUD,
    SNOW,
    BoardsCfg,
    Foam,
    FoamCfg,
    Gravel,
    GravelCfg,
    Hinges,
    Ice,
    IceCfg,
    Material,
    SeesawCfg,
    SoilField,
    Water,
    WaterCfg,
    WorldHook,
    boards_hook,
    foam_material,
    gravel_cfg,
    ice_material,
    seesaw_hook,
    soil_hook,
    water_hook,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

GROUND_PRIMS = r"/World/envs/env_.*/Ground.*"  # prim path regex of every rigid box of the strip

Ground = Literal[
    "flat",
    "pit",
    "sand",
    "gravel",
    "balance_boards",
    "seesaw",
    "snow",
    "mud",
    "foam",
    "ice",
    "water",
]
"""The pit flush with the runways (`flat`, and under the `seesaw`, `foam` and `ice`), sunken and empty,
or sunken and filled with a material."""
FLUSH = ("flat", "seesaw", "foam", "ice")
MATERIALS = ("gravel", "balance_boards", "snow", "mud")  # fill a straight-walled pit
NEWTON_ONLY = ("balance_boards", "seesaw", "snow", "mud")  # built by Newton world hooks
SOILS = {"snow": SNOW, "mud": MUD}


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

    Foam and ice are the pit floor's material; the Newton-only materials come from `world_hooks`.

    `sand` also sets the contact margin of the rigid boxes, so all grounds share the same contacts.
    `coupled_bodies` lists the scene's other rigid bodies (the robot) for the sand coupling.
    """
    if ground in MATERIALS and (layout.ramp_length or layout.side_ramp_length):
        raise ValueError(f"{ground} fills a straight-walled pit: set the ramp lengths to 0")
    for box in layout.boxes(sunken=ground not in FLUSH):
        prim = "Ground" + box.name.title().replace("_", "")
        cfg = kinematic_box_cfg(
            f"{{ENV_REGEX_NS}}/{prim}", box.size, box.center, sand, rot=box.quat_xyzw
        )
        if box.name == "pit_floor" and ground in ("foam", "ice"):
            floor = FoamCfg() if ground == "foam" else IceCfg()
            cfg.spawn.physics_material = (
                foam_material(floor) if isinstance(floor, FoamCfg) else ice_material(floor)
            )
            cfg.spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=floor.color)
        setattr(scene_cfg, f"ground_{box.name}", cfg)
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
    """Newton world-builder hooks that add the `ground`'s material; register them while the env is built.

    The water's hook only shows the surface: on other backends nothing calls it, and the water still acts.
    """
    if ground == "balance_boards":
        return [boards_hook(layout, BoardsCfg())]
    if ground == "seesaw":
        return [seesaw_hook(layout, SeesawCfg())]
    if ground in SOILS:
        return [soil_hook(layout, SOILS[ground])]
    if ground == "water":
        return [water_hook(layout, WaterCfg())]
    return []


def ground_runtime(
    ground: Ground, env: ManagerBasedEnv, layout: StripLayout, newton: bool
) -> list[Material]:
    """The runtime of the `ground` in a built env: reset per batch, updated after every env step."""
    if ground == "gravel":
        return [Gravel(env)]
    if ground in ("balance_boards", "seesaw"):
        return [Hinges(env)]
    if ground in SOILS:
        return [SoilField(env, layout, SOILS[ground])]
    if ground == "water":
        return [Water(env, layout, WaterCfg())]
    if ground == "foam" and newton:
        return [Foam(env)]
    if ground == "ice" and newton:
        return [Ice(env)]
    return []
