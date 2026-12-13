"""G1 left-right symmetry augmentation for PPO (rsl_rl `symmetry_cfg`): a mirrored copy of each sample.

The mirror is a column permutation and a sign per column, built term by term from the observation manager. Groups
not in `MIRRORED_GROUPS` are copied unmirrored, as in Isaac Lab. The ANYmal uses Isaac Lab's own function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs.mdp.actions.joint_actions import JointAction

# polar vectors (velocity, gravity), axial ones (angular velocity) and the (vx, vy, yaw rate) command
_VECTOR_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
# TODO: symmetry could be the default for the blind PPO, RMA and RWM runners, but RMA's and RWM's own groups
# (`env_factors`, `height_scan`, `history`, the world model's) need mirrors here first.
MIRRORED_GROUPS = ("policy",)

# From the joint axes in the USD: the roll and yaw joints (the waist's `torso_joint` is a yaw) and the fingers
# `one` to `six` (z axes) negate; the finger `zero` (y axis) does not.
_NEGATED = (
    "roll",
    "yaw",
    "torso_joint",
    *(f"_{n}_" for n in "one two three four five six".split()),
)


def _mirrored(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def joint_symmetry(joint_names: tuple[str, ...]) -> tuple[list[int], list[float]]:
    """Source index and sign of each joint: left and right swap."""
    perm = [joint_names.index(_mirrored(name)) for name in joint_names]
    sign = [-1.0 if any(key in name for key in _NEGATED) else 1.0 for name in joint_names]
    return perm, sign


def group_symmetry(
    env: ManagerBasedRLEnv, group: str, joint_names: tuple[str, ...]
) -> tuple[list[int], list[float]]:
    """Column permutation and signs of the mirror over an observation group."""
    manager = env.observation_manager
    joint_perm, joint_sign = joint_symmetry(joint_names)
    perm: list[int] = []
    sign: list[float] = []
    for name, (size,) in zip(
        manager.active_terms[group], manager.group_obs_term_dim[group], strict=True
    ):
        if name in _VECTOR_SIGNS:
            p, s = [0, 1, 2], list(_VECTOR_SIGNS[name])
        elif name in _JOINT_TERMS and size == len(joint_names):
            p, s = joint_perm, joint_sign
        else:
            raise NotImplementedError(f"no mirror of the observation term {group}/{name}")
        perm += [len(sign) + i for i in p]
        sign += s
    return perm, sign


def _apply(x: torch.Tensor, perm: list[int], sign: list[float]) -> torch.Tensor:
    return x[:, perm] * torch.tensor(sign, device=x.device)


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """rsl_rl's `data_augmentation_func`: the samples followed by their mirrored copy."""
    base = cast("ManagerBasedRLEnv", env.unwrapped)
    term = cast("JointAction", base.action_manager.get_term("joint_pos"))
    # the actions' joint order, which the joint terms share
    joints = tuple(term._joint_names)  # noqa: SLF001
    obs_aug = None
    if obs is not None:
        obs_aug = obs.repeat(2)
        for group in MIRRORED_GROUPS:
            if group in obs:
                mirrored = _apply(obs[group], *group_symmetry(base, group, joints))
                obs_aug[group][obs.batch_size[0] :] = mirrored
    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, _apply(actions, *joint_symmetry(joints))])
    return obs_aug, actions_aug
