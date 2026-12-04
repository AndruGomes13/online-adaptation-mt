"""Add the strip (runways, pit, side walls and the pit's ground) to an env config."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from oamt.grounds.base import GroundCfg
from oamt.grounds.boards import BoardsCfg
from oamt.grounds.foam import FoamCfg
from oamt.grounds.gravel import GravelCfg
from oamt.grounds.ice import IceCfg
from oamt.grounds.sand import FIRM_SAND, SAND
from oamt.grounds.seesaw import SeesawCfg
from oamt.grounds.soil import MEMORY_FOAM, MUD, SNOW
from oamt.grounds.water import WaterCfg
from oamt.sand.mpm import kinematic_box_cfg
from oamt.strip.layout import StripLayout

if TYPE_CHECKING:
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

Ground = Literal[
    "flat",
    "pit",
    "sand",
    "firm_sand",
    "gravel",
    "balance_boards",
    "seesaw",
    "snow",
    "mud",
    "foam",
    "memory_foam",
    "ice",
    "water",
]
"""No pit (`flat`), an empty pit (`pit`), or a pit holding a ground."""
GROUNDS: dict[str, GroundCfg] = {
    "flat": GroundCfg(),
    "pit": GroundCfg(),
    "sand": SAND,
    "firm_sand": FIRM_SAND,
    "gravel": GravelCfg(),
    "balance_boards": BoardsCfg(),
    "seesaw": SeesawCfg(),
    "snow": SNOW,
    "mud": MUD,
    "foam": FoamCfg(),
    "memory_foam": MEMORY_FOAM,
    "ice": IceCfg(),
    "water": WaterCfg(),
}


def ground_cfg(ground: Ground) -> GroundCfg:
    return GROUNDS[ground]


def dug(ground: Ground, layout: StripLayout) -> bool:
    """Whether the strip digs the pit, rather than leaving the runways' level ground under it."""
    return ground != "flat" and not layout.elevated


def pit_z(ground: Ground, layout: StripLayout) -> float | None:
    """The height the robot walks on over the pit, for the fall check; None: the dug floor, ramps included."""
    if ground == "flat" or (layout.elevated and ground == "pit"):
        return 0.0
    # dug-in sand keeps the pit floor of SUITE_VERSION 2, though the robot walks on the sand
    if ground in ("pit", "sand", "firm_sand") or ground_cfg(ground).stands_on_floor:
        return 0.0 if layout.elevated else None
    return layout.pit_depth if layout.elevated else 0.0


def add_strip(
    env_cfg: LocomotionVelocityRoughEnvCfg, layout: StripLayout, ground: Ground, newton: bool
) -> None:
    """Add the rigid boxes as `env_cfg.scene.ground_<name>`, then the `ground` in the pit."""
    cfg = ground_cfg(ground)
    for box in layout.boxes(dug(ground, layout)):
        prim = "Ground" + box.name.title().replace("_", "")
        setattr(
            env_cfg.scene,
            f"ground_{box.name}",
            kinematic_box_cfg(
                f"{{ENV_REGEX_NS}}/{prim}",
                box.size,
                box.center,
                cfg.contact_margin,
                rot=box.quat_xyzw,
            ),
        )
    cfg.add(env_cfg, layout.pit, newton)
