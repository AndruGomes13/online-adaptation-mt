"""Add the strip (runways, pit, side walls and the pit's material) to an env config."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from oamt.sand.mpm import kinematic_box_cfg
from oamt.strip.layout import StripLayout
from oamt.strip.materials.base import FlatCfg, MaterialCfg
from oamt.strip.materials.boards import BoardsCfg
from oamt.strip.materials.foam import FoamCfg
from oamt.strip.materials.gravel import GravelCfg
from oamt.strip.materials.ice import IceCfg
from oamt.strip.materials.sand import FIRM_SAND, SAND
from oamt.strip.materials.seesaw import SeesawCfg
from oamt.strip.materials.soil import MUD, SNOW
from oamt.strip.materials.water import WaterCfg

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
    "ice",
    "water",
]
"""The pit flush with the runways (`flat`), sunken and empty (`pit`), or holding a material."""
MATERIALS: dict[str, MaterialCfg] = {
    "flat": FlatCfg(),
    "pit": MaterialCfg(),
    "sand": SAND,
    "firm_sand": FIRM_SAND,
    "gravel": GravelCfg(),
    "balance_boards": BoardsCfg(),
    "seesaw": SeesawCfg(),
    "snow": SNOW,
    "mud": MUD,
    "foam": FoamCfg(),
    "ice": IceCfg(),
    "water": WaterCfg(),
}


def material(ground: Ground) -> MaterialCfg:
    return MATERIALS[ground]


def sunken(ground: Ground) -> bool:
    """Whether the pit floor lies `pit_depth` below the runways."""
    return not material(ground).flush


def walks_on_pit_floor(ground: Ground) -> bool:
    """Whether the robot walks on the sunken pit floor, not on the runways' level (falls count from there)."""
    return sunken(ground) and not material(ground).fills_pit


def add_strip(
    env_cfg: LocomotionVelocityRoughEnvCfg, layout: StripLayout, ground: Ground, newton: bool
) -> None:
    """Add the rigid boxes as `env_cfg.scene.ground_<name>`, then the `ground`'s material."""
    pit = material(ground)
    if pit.fills_pit and (layout.ramp_length or layout.side_ramp_length):
        raise ValueError(f"{ground} fills a straight-walled pit: set the ramp lengths to 0")
    for box in layout.boxes(sunken(ground)):
        prim = "Ground" + box.name.title().replace("_", "")
        setattr(
            env_cfg.scene,
            f"ground_{box.name}",
            kinematic_box_cfg(
                f"{{ENV_REGEX_NS}}/{prim}",
                box.size,
                box.center,
                pit.contact_margin,
                rot=box.quat_xyzw,
            ),
        )
    pit.configure(env_cfg, layout, newton)
