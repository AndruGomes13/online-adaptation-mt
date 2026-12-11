"""The Mixed per-tile task config: one robot per (tile, command) for `DURATION_S`, everything random off."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ObservationGroupCfg
from isaaclab.utils import configclass

from oamt.tasks.anymal_d.rma import BenchMixedRmaAdaptEnvCfg
from oamt.tasks.g1.bench import G1BenchMixedRmaAdaptEnvCfg
from oamt.tasks.perception import add_perception

if TYPE_CHECKING:  # a mixin: typed as the velocity env config, `object` at runtime
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

    _VelocityEnvCfg = LocomotionVelocityRoughEnvCfg
else:
    _VelocityEnvCfg = object

# (vx [m/s], vy [m/s], yaw rate [rad/s]); at <= 0.6 m/s for the duration a robot stays on its 8 m tile
COMMANDS = [(0.6, 0.0, 0.0), (-0.6, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 1.0)]
DURATION_S = 5.0
# One coefficient on the robot and the ground, which PhysX would multiply while MuJoCo takes the larger: "max" on the
# ground makes PhysX take the larger too. The slippery tiles still cap it (`slippery_material`).
FRICTION = 0.6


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
    """Mixed into the RMA phase-2 Mixed env: `policy` and `history` for phase 2, `env_factors` for the RMA oracle."""

    tile_commands: list[tuple[float, float, float]] = COMMANDS

    def __post_init__(self) -> None:
        super().__post_init__()
        gen = self.scene.terrain.terrain_generator
        assert gen is not None
        gen.seed = 0
        self.scene.num_envs = gen.num_rows * gen.num_cols * len(self.tile_commands)
        self.episode_length_s = DURATION_S
        # the generator keeps its curriculum layout; only the level moves stop
        self.curriculum.terrain_levels = None
        add_perception(self, self.perception_body)  # ty: ignore[missing-attribute]  # the robots' configs set it
        for group in vars(self.observations).values():
            if isinstance(group, ObservationGroupCfg):
                group.enable_corruption = False

        material = self.scene.terrain.physics_material  # shared with the compliant tiles
        material.static_friction = material.dynamic_friction = FRICTION
        # on the ground only: on the robot "max" would beat the slippery tiles
        material.friction_combine_mode = "max"
        events = self.events
        events.physics_material.params["static_friction_range"] = (FRICTION, FRICTION)
        events.physics_material.params["dynamic_friction_range"] = (FRICTION, FRICTION)
        events.add_base_mass = events.base_com = None
        events.base_external_force_torque = events.push_robot = None
        events.reset_base.params["pose_range"] = {}
        events.reset_base.params["velocity_range"] = {}
        events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

        # standing and heading envs are drawn in `_resample_command` only, so with it overridden none are
        self.commands.base_velocity.class_type = FixedVelocityCommand
        self.commands.base_velocity.debug_vis = False


@configclass
class MixedTilesEnvCfg(Tiles, BenchMixedRmaAdaptEnvCfg):
    """The ANYmal-D on the tiles."""


@configclass
class G1MixedTilesEnvCfg(Tiles, G1BenchMixedRmaAdaptEnvCfg):
    # the G1 trains forward and turning only
    tile_commands = [(0.6, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
