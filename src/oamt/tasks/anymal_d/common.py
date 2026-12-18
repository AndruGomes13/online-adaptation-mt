"""ANYmal-D pieces shared by every task: the pinned joint order, the training rewards, the world model's observation groups.

Upstream: robotic_world_model `tasks/velocity/config/anymal_d/flat_env_cfg.py` (1a603a1).
"""

from typing import cast

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg,
    RewardsCfg,
)

from oamt.grounds.soil import Foot
from oamt.tasks import mdp as oamt_mdp

# Policy I/O order of the joints and contact bodies, pinned because the backends parse the articulation
# differently (PhysX by joint type, Newton by leg) and a policy must transfer between them.
JOINT_NAMES = [
    f"{leg}_{joint}" for joint in ("HAA", "HFE", "KFE") for leg in ("LF", "LH", "RF", "RH")
]
THIGH_NAMES = [f"{leg}_THIGH" for leg in ("LF", "LH", "RF", "RH")]
FOOT_NAMES = [f"{leg}_FOOT" for leg in ("LF", "LH", "RF", "RH")]
FOOT = Foot(".*FOOT", radius=0.03)  # spherical feet


def _joints() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=list(JOINT_NAMES), preserve_order=True)


def _contacts(body_names: list[str]) -> SceneEntityCfg:
    return SceneEntityCfg("contact_forces", body_names=list(body_names), preserve_order=True)


def full_colliders(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    """Thighs and shanks collide too, as on Isaac Lab 3.0: Isaac Lab main's tasks pick `minimal` (feet and base)."""
    cast(UsdFileCfg, cfg.scene.robot.spawn).variants = {"Colliders": "full"}


def pin_joint_order(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    cfg.actions.joint_pos.joint_names = list(JOINT_NAMES)
    cfg.actions.joint_pos.preserve_order = True
    for term in (cfg.observations.policy.joint_pos, cfg.observations.policy.joint_vel):
        term.params["asset_cfg"] = _joints()


@configclass
class RewardsCfgTrain(RewardsCfg):
    stand_still = RewTerm(
        func=oamt_mdp.joint_pos_stand_still,
        weight=-1.0,
        params={"command_name": "base_velocity", "threshold": 0.05},
    )


@configclass
class ObservationsCfgRwm(ObservationsCfg):
    """The policy observations plus the world model's state, goal and labels (upstream's layout)."""

    @configclass
    class StateCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": _joints()})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": _joints()})
        joint_effort = ObsTerm(func=mdp.joint_effort, params={"asset_cfg": _joints()})

    @configclass
    class GoalCfg(ObsGroup):
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )

    @configclass
    class LabelsCfg(ObsGroup):
        """Contacts counted by the contact rewards, then the base contact that ends the episode."""

        undesired_contacts = ObsTerm(
            func=oamt_mdp.body_contact,
            params={"sensor_cfg": _contacts(THIGH_NAMES), "threshold": 1.0},
        )
        feet_contacts = ObsTerm(
            func=oamt_mdp.body_contact,
            params={"sensor_cfg": _contacts(FOOT_NAMES), "threshold": 1.0},
        )
        base_contact = ObsTerm(
            func=oamt_mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "threshold": 1.0,
            },
        )

    state: StateCfg = StateCfg()
    goal: GoalCfg = GoalCfg()
    labels: LabelsCfg = LabelsCfg()
