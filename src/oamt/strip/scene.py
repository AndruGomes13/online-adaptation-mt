"""Add the strip (runways, pit, side walls and the pit's ground) to an env config."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from oamt.grounds.base import GroundCfg
from oamt.grounds.foam import FoamCfg
from oamt.grounds.gravel import GravelCfg
from oamt.grounds.ice import IceCfg
from oamt.grounds.sand import FIRM_SAND, SAND, SAND_PILE
from oamt.grounds.soil import MEMORY_FOAM, MUD, MUD_PILE, SNOW, SNOW_PILE
from oamt.grounds.water import WaterCfg
from oamt.sand.mpm import kinematic_box_cfg
from oamt.strip.layout import StripLayout

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnvCfg

Ground = Literal[
    "flat",
    "pit",
    "sand",
    "firm_sand",
    "sand_pile",
    "gravel",
    "snow",
    "mud",
    "snow_pile",
    "mud_pile",
    "memory_foam",
    "foam",
    "ice",
    "water",
]
"""No pit (`flat`), an empty pit (`pit`), or a pit holding a ground; the piles stand on the runways (`elevated`)."""
GROUNDS: dict[str, GroundCfg] = {
    "flat": GroundCfg(),
    "pit": GroundCfg(),
    "sand": SAND,
    "firm_sand": FIRM_SAND,
    "sand_pile": SAND_PILE,
    "gravel": GravelCfg(),
    "snow": SNOW,
    "mud": MUD,
    "snow_pile": SNOW_PILE,
    "mud_pile": MUD_PILE,
    "memory_foam": MEMORY_FOAM,
    "foam": FoamCfg(),
    "ice": IceCfg(),
    "water": WaterCfg(),
}


def ground_cfg(name: str, newton: bool) -> GroundCfg:
    """The ground called `name`; refuses an unknown one and a Newton-only one on another backend."""
    if name not in GROUNDS:
        raise ValueError(f"unknown ground {name!r}; one of {', '.join(GROUNDS)}")
    ground = GROUNDS[name]
    if ground.newton_only and not newton:
        raise ValueError(f"the {name} ground is built by Newton; use a Newton physics preset")
    return ground


def pit_z(ground: Ground, layout: StripLayout) -> float | None:
    """The height the robot walks on over the pit, for the fall check; None: the dug floor, ramps included."""
    if ground == "flat":
        return 0.0
    on_floor = ground == "pit" or GROUNDS[ground].stands_on_floor
    if layout.elevated:
        return 0.0 if on_floor else layout.pit_depth
    # dug-in sand keeps the pit floor of SUITE_VERSION 2, though the robot walks on the sand
    return None if on_floor or ground in ("sand", "firm_sand") else 0.0


def add_strip(env_cfg: ManagerBasedEnvCfg, layout: StripLayout, ground: Ground) -> None:
    """Add the rigid boxes as `env_cfg.scene.ground_<name>`, then the `ground` in the pit."""
    if layout.elevated and ground in ("flat", "pit"):
        raise ValueError(f"elevated stands a ground on the runways; {ground!r} is none")
    cfg = GROUNDS[ground]
    # else the runways' level ground lies under the pit
    dug = ground != "flat" and not layout.elevated
    for box in layout.boxes(dug):
        prim = "Ground" + box.name.title().replace("_", "")
        box_cfg = kinematic_box_cfg(
            f"{{ENV_REGEX_NS}}/{prim}", box.size, box.center, cfg.contact_margin, rot=box.quat_xyzw
        )
        setattr(env_cfg.scene, f"ground_{box.name}", box_cfg)
    cfg.add(env_cfg, layout.pit)
