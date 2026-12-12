"""Symmetry augmentation for PPO (rsl_rl `symmetry_cfg`): mirrored copies of each sample, built from the terms.

Each transform is a column permutation and a sign per column, assembled term by term from the env's observation
manager, so one function serves both robots. The ANYmal gets Isaac Lab's three copies (left-right, front-back,
both), the G1 its left-right mirror. Groups not listed in `MIRRORED_GROUPS` (the world model's, RMA's) are copied
unmirrored, as Isaac Lab's ANYmal function does with every group but `policy`.
"""

from __future__ import annotations

import copy
import weakref
from typing import TYPE_CHECKING, cast

import torch
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg, RslRlSymmetryCfg
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs.mdp.actions.joint_actions import JointAction

LEFT_RIGHT, FRONT_BACK = "left_right", "front_back"
# a polar vector (velocity, gravity) and an axial one (angular velocity) under each mirror
_POLAR = {LEFT_RIGHT: (1.0, -1.0, 1.0), FRONT_BACK: (-1.0, 1.0, 1.0)}
_AXIAL = {LEFT_RIGHT: (-1.0, 1.0, -1.0), FRONT_BACK: (1.0, -1.0, -1.0)}
_VECTOR_TERMS = {"base_lin_vel": _POLAR, "projected_gravity": _POLAR, "base_ang_vel": _AXIAL}
# (vx, vy, yaw rate)
_COMMAND = {LEFT_RIGHT: (1.0, -1.0, -1.0), FRONT_BACK: (-1.0, 1.0, -1.0)}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
MIRRORED_GROUPS = ("policy",)

# G1: the finger joints `one` and `two` have opposite defaults on the two hands, so their axes mirror with a sign
# flip; the other fingers are taken to follow them (they never touch the ground)
_G1_NEGATED = (
    "roll",
    "yaw",
    "torso_joint",
    "_zero_",
    "_one_",
    "_two_",
    "_three_",
    "_four_",
    "_five_",
    "_six_",
)


def _anymal_joint(kind: str, name: str) -> tuple[str, float]:
    """`<side><end>_<joint>`: left-right swaps L/R and negates HAA, front-back swaps F/H and negates HFE and KFE."""
    side, end, joint = name[0], name[1], name[3:]
    if kind == LEFT_RIGHT:
        return f"{'R' if side == 'L' else 'L'}{end}_{joint}", -1.0 if joint == "HAA" else 1.0
    return f"{side}{'H' if end == 'F' else 'F'}_{joint}", -1.0 if joint in ("HFE", "KFE") else 1.0


def _g1_joint(kind: str, name: str) -> tuple[str, float]:
    """left_/right_ swapped; roll and yaw joints (the waist's `torso_joint` too) and the fingers negated."""
    if kind != LEFT_RIGHT:
        raise ValueError(f"the G1 has no {kind} symmetry")
    if name.startswith("left_"):
        mirrored = "right_" + name[5:]
    elif name.startswith("right_"):
        mirrored = "left_" + name[6:]
    else:
        mirrored = name
    return mirrored, -1.0 if any(key in name for key in _G1_NEGATED) else 1.0


def joint_symmetry(kind: str, joint_names: tuple[str, ...]) -> tuple[list[int], list[float]]:
    """Source index and sign of each joint under the mirror `kind`, for ANYmal or G1 joint names."""
    mirror = _g1_joint if joint_names[0].startswith(("left_", "right_")) else _anymal_joint
    perm, sign = [], []
    for name in joint_names:
        mirrored, s = mirror(kind, name)
        perm.append(joint_names.index(mirrored))
        sign.append(s)
    return perm, sign


def group_symmetry(
    env: ManagerBasedRLEnv, group: str, kind: str, joint_names: tuple[str, ...]
) -> tuple[list[int], list[float]]:
    """Column permutation and signs of the mirror `kind` over an observation group, term by term."""
    manager = env.observation_manager
    names = manager.active_terms[group]
    dims = manager.group_obs_term_dim[group]
    joint_perm, joint_sign = joint_symmetry(kind, joint_names)
    perm: list[int] = []
    sign: list[float] = []
    start = 0
    for name, dim in zip(names, dims, strict=True):
        (size,) = dim
        if name in _VECTOR_TERMS:
            p, s = [0, 1, 2], list(_VECTOR_TERMS[name][kind])
        elif name == "velocity_commands":
            p, s = [0, 1, 2], list(_COMMAND[kind])
        elif name in _JOINT_TERMS:
            if size != len(joint_names):
                raise ValueError(f"{group}/{name} has {size} columns for {len(joint_names)} joints")
            p, s = joint_perm, joint_sign
        else:
            raise NotImplementedError(f"no {kind} mirror of the observation term {group}/{name}")
        perm += [start + i for i in p]
        sign += s
        start += size
    return perm, sign


# per env: (group or "" for the actions, mirror, device) -> (permutation, signs)
_TRANSFORMS: weakref.WeakKeyDictionary[
    object, dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]]
] = weakref.WeakKeyDictionary()


def _transform(
    env: ManagerBasedRLEnv, group: str, kind: str, joints: tuple[str, ...], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    cache = _TRANSFORMS.setdefault(env, {})
    key = (group, kind, device)
    if key not in cache:
        perm, sign = (
            group_symmetry(env, group, kind, joints) if group else joint_symmetry(kind, joints)
        )
        cache[key] = (
            torch.tensor(perm, dtype=torch.long, device=device),
            torch.tensor(sign, device=device),
        )
    return cache[key]


def _kinds(joint_names: tuple[str, ...]) -> list[list[str]]:
    """The mirrors of each augmented copy after the original: G1 left-right; ANYmal also front-back and both."""
    if joint_names[0].startswith(("left_", "right_")):
        return [[LEFT_RIGHT]]
    return [[LEFT_RIGHT], [FRONT_BACK], [LEFT_RIGHT, FRONT_BACK]]


def _apply(
    x: torch.Tensor, env: ManagerBasedRLEnv, group: str, kinds: list[str], joints: tuple[str, ...]
) -> torch.Tensor:
    for kind in kinds:
        perm, sign = _transform(env, group, kind, joints, str(x.device))
        x = x[:, perm] * sign
    return x


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """rsl_rl's `data_augmentation_func`: the samples followed by each mirrored copy of them."""
    base = cast("ManagerBasedRLEnv", env.unwrapped)
    term = cast("JointAction", base.action_manager.get_term("joint_pos"))
    joints = tuple(term._joint_names)  # noqa: SLF001  # the action's joint order, which the joint terms share
    copies = _kinds(joints)
    obs_aug = None
    if obs is not None:
        n = obs.batch_size[0]
        obs_aug = obs.repeat(len(copies) + 1)
        for group in MIRRORED_GROUPS:
            if group not in obs.keys():
                continue
            for k, kinds in enumerate(copies, start=1):
                obs_aug[group][k * n : (k + 1) * n] = _apply(obs[group], base, group, kinds, joints)
    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat(
            [actions] + [_apply(actions, base, "", kinds, joints) for kinds in copies]
        )
    return obs_aug, actions_aug


def with_symmetry(algorithm: RslRlPpoAlgorithmCfg) -> RslRlPpoAlgorithmCfg:
    """A copy of the PPO settings that trains on the mirrored copies too (data augmentation, no mirror loss)."""
    algorithm = copy.deepcopy(algorithm)
    algorithm.symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=True, data_augmentation_func=compute_symmetric_states
    )
    return algorithm
