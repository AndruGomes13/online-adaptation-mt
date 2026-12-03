"""ANYmal-D pieces shared by every task: the pinned joint order, the training rewards, the RWM observation groups.

Upstream: robotic_world_model `config/anymal_d/flat_env_cfg.py` (82147f9).
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg,
    RewardsCfg,
)

from oamt.tasks import mdp as oamt_mdp

# Policy I/O order of the joints and contact bodies, pinned because the backends parse the articulation
# differently (PhysX by joint type, Newton by leg) and a policy must transfer between them.
JOINT_NAMES = [
    f"{leg}_{joint}" for joint in ("HAA", "HFE", "KFE") for leg in ("LF", "LH", "RF", "RH")
]
THIGH_NAMES = [f"{leg}_THIGH" for leg in ("LF", "LH", "RF", "RH")]
FOOT_NAMES = [f"{leg}_FOOT" for leg in ("LF", "LH", "RF", "RH")]


def _joints() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=list(JOINT_NAMES), preserve_order=True)


def _contacts(body_names: list[str]) -> SceneEntityCfg:
    return SceneEntityCfg("contact_forces", body_names=list(body_names), preserve_order=True)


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
class ObservationsCfgPretrain(ObservationsCfg):
    """The policy observations plus the dynamics model's inputs and output heads (order preserved)."""

    @configclass
    class SystemStateCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": _joints()})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": _joints()})
        joint_torque = ObsTerm(func=mdp.joint_effort, params={"asset_cfg": _joints()})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemActionCfg(ObsGroup):
        pred_actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemContactCfg(ObsGroup):
        thigh_contact = ObsTerm(
            func=oamt_mdp.body_contact,
            params={"sensor_cfg": _contacts(THIGH_NAMES), "threshold": 1.0},
        )
        foot_contact = ObsTerm(
            func=oamt_mdp.body_contact,
            params={"sensor_cfg": _contacts(FOOT_NAMES), "threshold": 1.0},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemTerminationCfg(ObsGroup):
        base_contact = ObsTerm(
            func=oamt_mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "threshold": 1.0,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    system_state: SystemStateCfg = SystemStateCfg()
    system_action: SystemActionCfg = SystemActionCfg()
    system_contact: SystemContactCfg = SystemContactCfg()
    system_termination: SystemTerminationCfg = SystemTerminationCfg()
