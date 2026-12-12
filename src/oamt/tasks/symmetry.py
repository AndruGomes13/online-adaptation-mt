"""Symmetry augmentation for PPO (rsl_rl `symmetry_cfg`): mirrored copies of each sample.

Each mirror is a column permutation and a sign per column, built term by term from the observation manager, so
one function serves both robots and the `perception` height map. The ANYmal gets Isaac Lab's three copies
(left-right, front-back, both), the G1 its left-right mirror. Groups not in `MIRRORED_GROUPS` are copied
unmirrored, as in Isaac Lab.
"""

from __future__ import annotations

import copy
import functools
from typing import TYPE_CHECKING, cast

import torch
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg, RslRlSymmetryCfg
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs.mdp.actions.joint_actions import JointAction

    from oamt.tasks.perception import height_map

LEFT_RIGHT, FRONT_BACK = "left_right", "front_back"
# polar vectors (velocity, gravity), axial ones (angular velocity) and the (vx, vy, yaw rate) command
_POLAR = {LEFT_RIGHT: (1.0, -1.0, 1.0), FRONT_BACK: (-1.0, 1.0, 1.0)}
_AXIAL = {LEFT_RIGHT: (-1.0, 1.0, -1.0), FRONT_BACK: (1.0, -1.0, -1.0)}
_COMMAND = {LEFT_RIGHT: (1.0, -1.0, -1.0), FRONT_BACK: (-1.0, 1.0, -1.0)}
_VECTOR_TERMS = {
    "base_lin_vel": _POLAR,
    "projected_gravity": _POLAR,
    "base_ang_vel": _AXIAL,
    "velocity_commands": _COMMAND,
}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
MIRRORED_GROUPS = ("policy", "perception")

# G1: roll and yaw joints (the waist's `torso_joint` is a yaw) negate. The fingers `one` and `two` have opposite
# defaults on the two hands, so they negate too; the other fingers are taken to follow them.
_G1_NEGATED = (
    "roll",
    "yaw",
    "torso_joint",
    *(f"_{n}_" for n in "zero one two three four five six".split()),
)


def _is_g1(joint_names: tuple[str, ...]) -> bool:
    return any(name.startswith("left_") for name in joint_names)


def _anymal_joint(kind: str, name: str) -> tuple[str, float]:
    """`<side><end>_<joint>`: left-right swaps L/R and negates HAA, front-back swaps F/H and negates HFE and KFE."""
    side, end, joint = name[0], name[1], name[3:]
    if kind == LEFT_RIGHT:
        return f"{'R' if side == 'L' else 'L'}{end}_{joint}", -1.0 if joint == "HAA" else 1.0
    return f"{side}{'H' if end == 'F' else 'F'}_{joint}", -1.0 if joint in ("HFE", "KFE") else 1.0


def _g1_joint(kind: str, name: str) -> tuple[str, float]:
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
    """Source index and sign of each joint under the mirror `kind`."""
    mirror = _g1_joint if _is_g1(joint_names) else _anymal_joint
    pairs = [mirror(kind, name) for name in joint_names]
    return [joint_names.index(name) for name, _ in pairs], [s for _, s in pairs]


def _grid_flip(term: height_map, kind: str) -> list[int]:
    """Source point of each height-map point under the mirror: y flipped left-right, x front-back."""
    nx = int((term.points[:, 1] == term.points[0, 1]).sum())  # x fastest (`grid_points`)
    grid = torch.arange(len(term.points)).view(-1, nx)
    return grid.flip(0 if kind == LEFT_RIGHT else 1).flatten().tolist()


def group_symmetry(
    env: ManagerBasedRLEnv, group: str, kind: str, joint_names: tuple[str, ...]
) -> tuple[list[int], list[float]]:
    """Column permutation and signs of the mirror `kind` over an observation group."""
    manager = env.observation_manager
    joint_perm, joint_sign = joint_symmetry(kind, joint_names)
    perm: list[int] = []
    sign: list[float] = []
    cfgs = manager._group_obs_term_cfgs[group]  # noqa: SLF001  # no public lookup of the term instances
    for name, (size,), cfg in zip(
        manager.active_terms[group], manager.group_obs_term_dim[group], cfgs, strict=True
    ):
        if name in _VECTOR_TERMS:
            p, s = [0, 1, 2], list(_VECTOR_TERMS[name][kind])
        elif name in _JOINT_TERMS:
            if size != len(joint_names):
                raise ValueError(f"{group}/{name} has {size} columns for {len(joint_names)} joints")
            p, s = joint_perm, joint_sign
        elif name == "height_map":
            p, s = _grid_flip(cast("height_map", cfg.func), kind), [1.0] * size
        else:
            raise NotImplementedError(f"no {kind} mirror of the observation term {group}/{name}")
        perm += [len(sign) + i for i in p]
        sign += s
    return perm, sign


@functools.cache
def _transform(
    env: ManagerBasedRLEnv, group: str, kind: str, joints: tuple[str, ...], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """`group_symmetry` as tensors, or with `group` "" the actions' `joint_symmetry`."""
    perm, sign = group_symmetry(env, group, kind, joints) if group else joint_symmetry(kind, joints)
    return torch.tensor(perm, dtype=torch.long, device=device), torch.tensor(sign, device=device)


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
    # the action's joint order, which the joint terms share (`pin_joint_order` sets it, not the robot)
    joints = tuple(term._joint_names)  # noqa: SLF001
    copies = [[LEFT_RIGHT]]
    if not _is_g1(joints):
        copies += [[FRONT_BACK], [LEFT_RIGHT, FRONT_BACK]]
    obs_aug = None
    if obs is not None:
        n = obs.batch_size[0]
        obs_aug = obs.repeat(len(copies) + 1)
        for group in MIRRORED_GROUPS:
            if group in obs:
                for k, kinds in enumerate(copies, start=1):
                    obs_aug[group][k * n : (k + 1) * n] = _apply(
                        obs[group], base, group, kinds, joints
                    )
    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, *(_apply(actions, base, "", k, joints) for k in copies)])
    return obs_aug, actions_aug


# TODO: try symmetry as the default for the blind PPO, RMA and RWM runners too: on the blind ANYmal it removed the
# sideways drift and raised forward tracking (#51). RMA's and RWM's own groups (`env_factors`, `height_scan`,
# `history`, the world model's) need mirrors in `MIRRORED_GROUPS` first, or the critic sees them unmirrored next to
# mirrored actions.
def with_symmetry(algorithm: RslRlPpoAlgorithmCfg) -> RslRlPpoAlgorithmCfg:
    """A copy of `algorithm` that also trains on the mirrored copies (data augmentation, no mirror loss)."""
    algorithm = copy.deepcopy(algorithm)
    algorithm.symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=True, data_augmentation_func=compute_symmetric_states
    )
    return algorithm
