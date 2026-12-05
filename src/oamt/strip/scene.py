"""Add the strip (runways, pit, side walls and optionally sand) to a Newton scene config."""

from __future__ import annotations

from typing import Literal

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg

from oamt.sand.mpm import SandCfg, add_sand, kinematic_box_cfg
from oamt.strip.layout import StripLayout

GROUND_PRIMS = r"/World/envs/env_.*/Ground.*"  # prim path regex of every rigid box of the strip

Ground = Literal["flat", "pit", "sand", "firm_sand"]
"""The pit filled flush with the runways, sunken and empty, or sunken and full of sand (`SANDS`)."""
SANDS = {
    "sand": 0.6,
    "firm_sand": 0.9,
}  # internal friction; the voxel size and density are `SandCfg`'s


def strip_sand_cfg(layout: StripLayout, ground: Ground = "sand") -> SandCfg:
    """The sand of `ground` (any non-sand ground: the default sand, whose spacing sets the contact margins)."""
    return SandCfg(*layout.sand_region(), friction=SANDS.get(ground, SANDS["sand"]))


def add_strip(
    scene_cfg: InteractiveSceneCfg,
    sim_cfg: SimulationCfg,
    layout: StripLayout,
    sand: SandCfg,
    ground: Ground,
    coupled_bodies: list[str],
) -> None:
    """Add the rigid boxes as `scene_cfg.ground_<name>` and, for a sand ground, the sand as `scene_cfg.sand`.

    `sand` also sets the contact margin of the rigid boxes, so all grounds share the same contacts.
    `coupled_bodies` lists the scene's other rigid bodies (the robot) for the sand coupling.
    """
    for box in layout.boxes(sunken=ground != "flat"):
        prim = "Ground" + box.name.title().replace("_", "")
        setattr(
            scene_cfg,
            f"ground_{box.name}",
            kinematic_box_cfg(
                f"{{ENV_REGEX_NS}}/{prim}", box.size, box.center, sand, rot=box.quat_xyzw
            ),
        )
    if ground in SANDS:
        add_sand(
            scene_cfg,
            sim_cfg,
            sand,
            [*coupled_bodies, GROUND_PRIMS],
            particle_mask=layout.above_floor,
        )
