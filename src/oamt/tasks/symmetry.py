"""Left-right symmetry augmentation for PPO (rsl_rl `symmetry_cfg`): a mirrored copy of each sample.

`use_symmetry` turns it on for a runner. The G1's mirror is a column permutation and a sign per column, built term
by term from the observation manager. Only the `policy` group is mirrored; the other groups are copied unmirrored,
as in Isaac Lab. The ANYmal uses Isaac Lab's own function.

TODO: symmetry could be the default for the blind PPO, RMA and RWM runners, but RMA's and RWM's own groups
(`env_factors`, `height_scan`, `history`, the world model's) need mirrors first.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg

# polar vectors (velocity, gravity), axial ones (angular velocity) and the (vx, vy, yaw rate) command
_VECTOR_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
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
    # the order of the actions and joint observations, which take every joint
    joints = tuple(base.scene["robot"].joint_names)
    obs_aug = None
    if obs is not None:
        obs_aug = obs.repeat(2)
        mirrored = _apply(obs["policy"], *group_symmetry(base, "policy", joints))
        obs_aug["policy"][obs.batch_size[0] :] = mirrored
    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, _apply(actions, *joint_symmetry(joints))])
    return obs_aug, actions_aug


def use_symmetry(runner: RslRlOnPolicyRunnerCfg, func: Callable[..., object]) -> None:
    """PPO also trains on the mirrored copy of each sample that `func` makes."""
    runner.algorithm.symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=True, data_augmentation_func=func
    )
