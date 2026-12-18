"""What the benchmark sets on any robot's rough velocity task: PhysX, no height scan, and the friction randomization."""

from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RoughPhysicsCfg,
)

from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.mdp import DYNAMIC_FRICTION_RANGE, STATIC_FRICTION_RANGE


def blind_on_physx(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    physics = cfg.sim.physics
    assert isinstance(physics, RoughPhysicsCfg)
    # the rough preset picks Newton; the project trains on PhysX (the preset field is typed loosely)
    physics.default = physics.ovphysx
    # Newton: the elliptic cone holds mu in every direction as PhysX does (pyramidal: about mu / sqrt(2) diagonally);
    # impratio stiffens the friction rows so a foot below the limit holds instead of creeping
    physics.newton_mjwarp.solver_cfg.cone = "elliptic"
    physics.newton_mjwarp.solver_cfg.impratio = 100.0
    cfg.scene.height_scanner = None
    cfg.observations.policy.height_scan = None


def randomize_friction(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    """One friction per robot, where Isaac Lab's task gives every robot 0.8 / 0.6 (static / dynamic).

    The ground's 1.0 under "multiply" makes it the contact's.
    """
    term = cfg.events.physics_material
    term.func = oamt_mdp.robot_friction
    term.params = {
        "static_friction_range": STATIC_FRICTION_RANGE,
        "dynamic_friction_range": DYNAMIC_FRICTION_RANGE,
    }
