"""The eps-conditioned ANYmal-D tasks: training on the benchmark's rough task, and evaluation grounds.

Training adds to `Oamt-Bench-Rough-RandFriction` (random friction, privileged critic) the eps command and its pushes,
eps in the policy observation (so in the critic's too) and the push's force in the critic's `env_factors`; Isaac
Lab's own velocity pushes go, so eps = 0 means no disturbance at all. A fixed-eps baseline is the same task with
`env.commands.eps.eps_range=[e,e]`.

Evaluation tasks run the blind base (the actor is the same; no height scanners), keep eps and the level apart (both set by the caller), never redraw eps within an episode, fix the
robot's mass (the observer's nominal) and let the floor decide the friction, as the tiles do.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity import mdp

from oamt.safe_eps.disturbance import EpsilonCommand, EpsilonCommandCfg
from oamt.safe_eps.lane import LaneTerrainImporterCfg
from oamt.tasks.anymal_d.bench import (
    BenchRoughEnvCfg,
    BenchRoughPrivilegedEnvCfg,
    BenchRoughRandFrictionPrivilegedEnvCfg,
    BenchRoughRandFrictionPrivilegedPPORunnerCfg,
)
from oamt.terrain.blocks import BlockTerrainImporterCfg
from oamt.tiles.env import ISAAC_FRICTION, newton_floor_like_physx

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg


def push_force(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The critic's privileged push: its force on the base, world frame, as a share of `max_force`."""
    term = cast(EpsilonCommand, env.command_manager.get_term("eps"))
    return term.applied_force_w / term.cfg.max_force


def add_push_after_grounds(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Interval event after the grounds' (which reset the base's wrench, then add their forces): add the push."""
    cast(EpsilonCommand, env.command_manager.get_term("eps")).write_wrench(add=True)


def add_eps(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    """The eps command and its pushes, eps last in the policy observation, the push in `env_factors` if present."""
    cfg.commands.eps = EpsilonCommandCfg()  # ty: ignore[unresolved-attribute]  # the commands cfg takes any term
    cfg.observations.policy.eps = ObsTerm(  # ty: ignore[unresolved-attribute]
        func=mdp.generated_commands, params={"command_name": "eps"}
    )
    factors = getattr(cfg.observations, "env_factors", None)
    if factors is not None:
        factors.disturbance = ObsTerm(func=push_force)
    cfg.events.push_robot = None
    cfg.events.base_external_force_torque = None
    if getattr(cfg.events, "grounds", None) is not None:
        # the grounds run every step after the commands, resetting the wrench first; this term comes after them
        cfg.commands.eps.write_wrench = False  # ty: ignore[unresolved-attribute]
        cfg.events.eps_push = EventTerm(  # ty: ignore[unresolved-attribute]
            func=add_push_after_grounds,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            is_global_time=True,
        )
    sensor = cfg.scene.contact_forces
    if sensor is not None:  # the observer averages a control step's contact forces
        sensor.history_length = max(sensor.history_length, cfg.decimation)


def for_evaluation(
    cfg: LocomotionVelocityRoughEnvCfg, floor: tuple[float, float] = ISAAC_FRICTION
) -> None:
    """Eps and the level set by the caller, nominal mass, the floor's friction `floor` (static, dynamic)."""
    eps = cast(EpsilonCommandCfg, cfg.commands.eps)  # ty: ignore[unresolved-attribute]
    eps.level_is_eps = False
    eps.resampling_time_range = (1.0e9, 1.0e9)
    events = cfg.events
    events.add_base_mass = events.base_com = None
    events.physics_material.params["static_friction_range"] = (1.0, 1.0)
    events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
    events.newton_floor_like_physx = EventTerm(func=newton_floor_like_physx, mode="startup")  # ty: ignore[unresolved-attribute]
    terrain = cfg.scene.terrain
    if terrain is not None:
        terrain.physics_material.static_friction, terrain.physics_material.dynamic_friction = floor
    cfg.curriculum.terrain_levels = None
    sensor = cfg.scene.contact_forces
    if sensor is not None:
        # every physics step: the sensors' float32 timestamps miss updates once an episode passes ~60 s
        # (t + dt rounds by more than their 1e-6 tolerance), which misaligns the observer's contact history
        sensor.update_period = 0.0
    for group in (cfg.observations.policy,):
        group.enable_corruption = False


@configclass
class EpsRoughEnvCfg(BenchRoughRandFrictionPrivilegedEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_eps(self)


@configclass
class EpsRoughAdversarialEnvCfg(EpsRoughEnvCfg):
    """Pushes at the top of the budget, sideways along the sway (`EpsilonCommandCfg.adversarial`)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.eps.adversarial = True  # ty: ignore[unresolved-attribute]


@configclass
class EpsRoughFixedFrictionEnvCfg(BenchRoughPrivilegedEnvCfg):
    """Isaac Lab's fixed 0.8 / 0.6 friction: trains on Newton too (the random-friction event is PhysX only)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_eps(self)


@configclass
class EpsPPORunnerCfg(BenchRoughRandFrictionPrivilegedPPORunnerCfg):
    experiment_name = "anymal_d_eps_rough"


@configclass
class EpsEvalRoughEnvCfg(BenchRoughEnvCfg):
    """Isaac Lab's rough terrain, robots on every level and type (`terrain.terrain_types` / `terrain_levels`)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        add_eps(self)
        for_evaluation(self)
        self.scene.terrain.max_init_terrain_level = None
        gen = self.scene.terrain.terrain_generator
        assert gen is not None
        gen.seed = 0
        gen.curriculum = True  # columns by type, rows by difficulty


@configclass
class EpsEvalFlatEnvCfg(BenchRoughEnvCfg):
    floor: tuple[float, float] = ISAAC_FRICTION

    def __post_init__(self) -> None:
        super().__post_init__()
        add_eps(self)
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        for_evaluation(self, self.floor)


@configclass
class EpsEvalSlipperyEnvCfg(EpsEvalFlatEnvCfg):
    """Below the training friction (0.3-1.2)."""

    floor: tuple[float, float] = (0.2, 0.2)


@configclass
class EpsEvalHeavyEnvCfg(EpsEvalFlatEnvCfg):
    """A base 50% heavier, past the training's +-25%."""

    def __post_init__(self) -> None:
        super().__post_init__()
        from isaaclab_tasks.core.velocity.velocity_env_cfg import EventsCfg  # noqa: PLC0415

        self.events.add_base_mass = EventsCfg().add_base_mass
        self.events.add_base_mass.params["mass_distribution_params"] = (1.5, 1.5)


@configclass
class EpsEvalSoftEnvCfg(EpsEvalFlatEnvCfg):
    """One soft block (k = 5e3 N/m per contact, as the softest tile), compliant on PhysX and on Newton."""

    def __post_init__(self) -> None:
        super().__post_init__()
        terrain = cast(TerrainImporterCfg, self.scene.terrain)
        self.scene.terrain = BlockTerrainImporterCfg(
            prim_path=terrain.prim_path,
            physics_material=terrain.physics_material,
            block_size=200.0,
            stiffness=[5.0e3],
            damping=[150.0],
            friction=[ISAAC_FRICTION],
        )


@configclass
class EpsEvalLaneEnvCfg(EpsEvalFlatEnvCfg):
    """The regime lane (`oamt.safe_eps.lane`): rigid, soft, slippery, rigid, ramp, plateau along +x."""

    def __post_init__(self) -> None:
        super().__post_init__()
        terrain = cast(TerrainImporterCfg, self.scene.terrain)
        self.scene.terrain = LaneTerrainImporterCfg(
            prim_path=terrain.prim_path, physics_material=terrain.physics_material
        )


def eps_arena_env_cfg(ground: str) -> object:
    """The arena on `ground` (Newton) with eps; the arena has no contact sensor, so no observer there."""
    from oamt.arena.env import arena_env_cfg  # noqa: PLC0415

    cfg = arena_env_cfg(ground, "AnymalD")
    add_eps(cfg)
    eps = cast(EpsilonCommandCfg, cfg.commands.eps)  # ty: ignore[unresolved-attribute]
    eps.level_is_eps = False
    eps.resampling_time_range = (1.0e9, 1.0e9)
    return cfg
