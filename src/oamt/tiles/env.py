"""The tiles tasks' configs: one robot per (tile, command) for `DURATION_S`, everything random off.

`RoughTiles` is the rough terrain the policies train on, `BlockTiles` flat blocks of several stiffnesses and frictions.
The floor decides the friction of a contact: the robot's is 1.0, which PhysX multiplies with the floor's, and on
Newton the floor has priority. Newton has one friction coefficient, the dynamic one here, so Isaac Lab's 0.8 / 0.6 is
0.6 there.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass

from oamt.tasks.anymal_d.bench import BenchRoughEnvCfg
from oamt.tasks.g1.bench import G1BenchRoughEnvCfg
from oamt.tasks.perception import add_perception
from oamt.tasks.rma import add_history
from oamt.terrain.blocks import BlockTerrainImporterCfg
from oamt.terrain.rough import column_sub_terrains

if TYPE_CHECKING:  # a mixin: typed as the velocity env config, `object` at runtime
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

    _VelocityEnvCfg = LocomotionVelocityRoughEnvCfg
else:
    _VelocityEnvCfg = object

# (vx [m/s], vy [m/s], yaw rate [rad/s]); at <= 0.6 m/s for the duration a robot stays on its tile (8 m or wider)
COMMANDS = [(0.6, 0.0, 0.0), (-0.6, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 1.0)]
# the G1 trains forward and turning only
G1_COMMANDS = [(0.6, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
DURATION_S = 5.0

ISAAC_FRICTION = (0.8, 0.6)  # (static, dynamic) of the contacts in Isaac Lab's rough task
FRICTIONS = [ISAAC_FRICTION, (0.6, 0.6), (0.45, 0.45), (0.3, 0.3)]
STIFFNESSES = [5.0e3, 1.0e4, 2.0e4, 5.0e4, 1.0e5, 2.0e5, 5.0e5, 0.0]  # [N/m], 0 = rigid
# [N s/m]; the same damping ratio on every soft block
DAMPINGS = [150.0 * (k / 5.0e3) ** 0.5 for k in STIFFNESSES]


def newton_floor_like_physx(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
    """Startup event: on Newton, the soft blocks act like PhysX's compliant contact and the floor decides the friction."""
    from oamt.grounds.base import on_newton  # noqa: PLC0415  # loads USD, which must wait for Kit
    from oamt.terrain.mujoco_contacts import prioritize_shapes, soft_shapes_like_physx  # noqa: PLC0415

    if on_newton(env.cfg):
        terrain = env.scene.terrain
        assert terrain is not None
        floor = f"^{re.escape(terrain.cfg.prim_path)}/"
        soft_shapes_like_physx(f"{floor}soft_")
        prioritize_shapes(floor)


class FixedVelocityCommand(UniformVelocityCommand):
    """`tile_commands[i % len(tile_commands)]` for env i, from the first sampling on."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        commands = cast(Tiles, env.cfg).tile_commands
        self.commands = torch.tensor(commands, device=self.device).repeat(
            self.num_envs // len(commands), 1
        )

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        self.vel_command_b[env_ids] = self.commands[env_ids]


@configclass
class Tiles(_VelocityEnvCfg):
    """Mixed into a robot's rough task: `policy`, plus the `history` of RMA and the `perception` of perceptive policies."""

    tile_commands: list[tuple[float, float, float]] = COMMANDS

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = DURATION_S
        # the generator keeps its curriculum layout; only the level moves stop
        self.curriculum.terrain_levels = None
        add_history(self.observations)
        add_perception(self, self.perception_body)  # ty: ignore[missing-attribute]  # the robots' configs set it
        for group in vars(self.observations).values():
            if isinstance(group, ObservationGroupCfg):
                group.enable_corruption = False

        events = self.events
        events.newton_floor_like_physx = EventTerm(  # ty: ignore[missing-attribute]
            func=newton_floor_like_physx, mode="startup"
        )
        events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        events.add_base_mass = events.base_com = None
        events.base_external_force_torque = events.push_robot = None
        events.reset_base.params["pose_range"] = {}
        events.reset_base.params["velocity_range"] = {}
        events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

        # standing and heading envs are drawn in `_resample_command` only, so with it overridden none are
        self.commands.base_velocity.class_type = FixedVelocityCommand
        self.commands.base_velocity.debug_vis = False

    def tile_groups(self) -> list[list[list[str]]]:
        """Per (row, column), the names its episodes are summarized under."""
        raise NotImplementedError


@configclass
class RoughTiles(Tiles):
    def __post_init__(self) -> None:
        super().__post_init__()
        terrain = self.scene.terrain
        material = terrain.physics_material
        material.static_friction, material.dynamic_friction = ISAAC_FRICTION
        gen = terrain.terrain_generator
        assert gen is not None
        gen.seed = 0
        self.scene.num_envs = gen.num_rows * gen.num_cols * len(self.tile_commands)

    def tile_groups(self) -> list[list[list[str]]]:
        gen = self.scene.terrain.terrain_generator
        assert gen is not None
        return [[[name] for name in column_sub_terrains(gen)]] * gen.num_rows


@configclass
class BlockTiles(Tiles):
    def __post_init__(self) -> None:
        super().__post_init__()
        terrain = self.scene.terrain
        self.scene.terrain = BlockTerrainImporterCfg(
            prim_path=terrain.prim_path,
            physics_material=cast(RigidBodyMaterialBaseCfg, terrain.physics_material),
            stiffness=STIFFNESSES,
            damping=DAMPINGS,
            friction=FRICTIONS,
        )
        self.scene.num_envs = len(STIFFNESSES) * len(FRICTIONS) * len(self.tile_commands)

    def tile_groups(self) -> list[list[list[str]]]:
        terrain = cast(BlockTerrainImporterCfg, self.scene.terrain)
        stiffness = [f"k={k:.0e}" if k > 0 else "rigid" for k in terrain.stiffness]
        friction = [
            f"mu={static:.2f}" if static == dynamic else f"mu={static:.2f}-{dynamic:.2f}"
            for static, dynamic in terrain.friction
        ]
        return [[[k, mu] for mu in friction] for k in stiffness]


@configclass
class RoughTilesEnvCfg(RoughTiles, BenchRoughEnvCfg):
    """The ANYmal-D on the rough tiles."""


@configclass
class BlockTilesEnvCfg(BlockTiles, BenchRoughEnvCfg):
    """The ANYmal-D on the blocks."""


@configclass
class G1RoughTilesEnvCfg(RoughTiles, G1BenchRoughEnvCfg):
    tile_commands = G1_COMMANDS


@configclass
class G1BlockTilesEnvCfg(BlockTiles, G1BenchRoughEnvCfg):
    tile_commands = G1_COMMANDS
