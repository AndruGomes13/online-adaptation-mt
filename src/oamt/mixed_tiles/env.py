"""The Mixed per-tile task config: one robot per (tile, command) for `DURATION_S`, everything random off."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ObservationGroupCfg
from isaaclab.utils import configclass

from oamt.tasks.anymal_d.rma import BenchMixedRmaAdaptEnvCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

# (vx [m/s], vy [m/s], yaw rate [rad/s]); at <= 0.6 m/s for the duration a robot stays on its 8 m tile
COMMANDS = ((0.6, 0.0, 0.0), (-0.6, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 1.0))
DURATION_S = 5.0
# One coefficient per body and "max" combine on PhysX: PhysX otherwise multiplies the robot's 0.6 and the
# ground's 1.0 while MuJoCo takes the larger of the two, a hidden 0.6 vs 1.0 difference.
FRICTION = 0.6


class FixedVelocityCommand(UniformVelocityCommand):
    """`COMMANDS[i % len(COMMANDS)]` for env i, from the first sampling on."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        n = len(COMMANDS)
        self.commands = torch.tensor(
            [COMMANDS[i % n] for i in range(env.num_envs)], dtype=torch.float, device=env.device
        )
        super().__init__(cfg, env)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        self.vel_command_b[env_ids] = self.commands[env_ids]


@configclass
class FixedVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = FixedVelocityCommand


@configclass
class MixedTilesEnvCfg(BenchMixedRmaAdaptEnvCfg):
    """The RMA phase-2 Mixed env, which holds every benchmark policy's observation groups."""

    def __post_init__(self) -> None:
        super().__post_init__()
        gen = self.scene.terrain.terrain_generator
        assert gen is not None
        gen.seed = 0
        self.scene.num_envs = gen.num_rows * gen.num_cols * len(COMMANDS)
        self.episode_length_s = DURATION_S
        # the generator keeps its curriculum layout; only the level moves stop
        self.curriculum.terrain_levels = None
        for group in vars(self.observations).values():
            if isinstance(group, ObservationGroupCfg):
                group.enable_corruption = False

        material = self.scene.terrain.physics_material  # shared with the compliant tiles
        material.static_friction = material.dynamic_friction = FRICTION
        material.friction_combine_mode = "max"
        self.sim.physics_material = material
        events = self.events
        events.physics_material.params["static_friction_range"] = (FRICTION, FRICTION)
        events.physics_material.params["dynamic_friction_range"] = (FRICTION, FRICTION)
        events.add_base_mass = events.base_com = None
        events.base_external_force_torque = events.push_robot = None
        events.reset_base.params["pose_range"] = {}
        events.reset_base.params["velocity_range"] = {}
        events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

        command = self.commands.base_velocity
        self.commands.base_velocity = FixedVelocityCommandCfg(
            asset_name=command.asset_name,
            resampling_time_range=(1.0e6, 1.0e6),
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            heading_command=False,
            ranges=command.ranges,
        )
