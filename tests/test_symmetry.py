"""Symmetry augmentation: the term-built transforms against Isaac Lab's ANYmal function, and the G1 mirror."""

import random
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tensordict import TensorDict

from oamt.tasks.perception import grid_points
from oamt.tasks.symmetry import (
    FRONT_BACK,
    LEFT_RIGHT,
    compute_symmetric_states,
    group_symmetry,
    joint_symmetry,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

ANYMAL_JOINTS = [
    f"{side}{end}_{joint}" for side in "LR" for end in "FH" for joint in ("HAA", "HFE", "KFE")
]
G1_JOINTS = [
    *(
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw")
    ),
    *(
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in ("knee", "ankle_pitch", "ankle_roll")
    ),
    "torso_joint",
    *(f"{side}_{finger}_joint" for side in ("left", "right") for finger in ("zero", "one", "two")),
]
BASE_TERMS = [
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
]


class FakeEnv:
    """The parts of an env that ours and Isaac Lab's symmetry functions read (hashable, as `_transform` needs)."""

    def __init__(self, joints: list[str], groups: dict[str, list[tuple[str, int]]]) -> None:
        points = grid_points((1.6, 1.0), 0.1, "cpu")
        self.unwrapped = self
        self.scene = {
            "robot": SimpleNamespace(joint_names=joints)
        }  # read by Isaac Lab's function only
        self.action_manager = SimpleNamespace(
            get_term=lambda _: SimpleNamespace(_joint_names=joints)
        )
        self.observation_manager = SimpleNamespace(
            active_terms={g: [name for name, _ in terms] for g, terms in groups.items()},
            group_obs_term_dim={g: [(size,) for _, size in terms] for g, terms in groups.items()},
            # the height map's points, for its grid flip
            _group_obs_term_cfgs={
                g: [SimpleNamespace(func=SimpleNamespace(points=points)) for _ in terms]
                for g, terms in groups.items()
            },
        )


def fake_env(joints: list[str], groups: dict[str, list[tuple[str, int]]]) -> "ManagerBasedRLEnv":
    return cast("ManagerBasedRLEnv", FakeEnv(joints, groups))


def policy_terms(joints: int) -> list[tuple[str, int]]:
    return [*BASE_TERMS, ("joint_pos", joints), ("joint_vel", joints), ("actions", joints)]


def test_anymal_matches_isaac_lab_with_its_height_scan_as_the_perception_group() -> None:
    anymal = pytest.importorskip("isaaclab_tasks.core.velocity.mdp.symmetry.anymal")
    joints = ANYMAL_JOINTS.copy()
    random.Random(0).shuffle(joints)  # resolved by name, whatever the backend's order
    ours = fake_env(joints, {"policy": policy_terms(12), "perception": [("height_map", 187)]})
    theirs = fake_env(joints, {"policy": [*policy_terms(12), ("height_scan", 187)]})
    policy, scan, actions = torch.randn(5, 48), torch.randn(5, 187), torch.randn(5, 12)
    obs = TensorDict({"policy": policy, "perception": scan}, batch_size=[5])
    obs_aug, actions_aug = compute_symmetric_states(ours, obs, actions)
    expected_obs, expected_actions = anymal.compute_symmetric_states(
        theirs, TensorDict({"policy": torch.cat([policy, scan], dim=1)}, batch_size=[5]), actions
    )
    assert obs_aug is not None and actions_aug is not None
    assert torch.equal(
        torch.cat([obs_aug["policy"], obs_aug["perception"]], dim=1), expected_obs["policy"]
    )
    assert torch.equal(actions_aug, expected_actions)


@pytest.mark.parametrize(
    ("joints", "kinds"), [(ANYMAL_JOINTS, (LEFT_RIGHT, FRONT_BACK)), (G1_JOINTS, (LEFT_RIGHT,))]
)
def test_each_mirror_undoes_itself(joints: list[str], kinds: tuple[str, ...]) -> None:
    env = fake_env(
        joints, {"policy": policy_terms(len(joints)), "perception": [("height_map", 187)]}
    )
    for group, size in (("policy", 12 + 3 * len(joints)), ("perception", 187)):
        for kind in kinds:
            perm, sign = map(torch.tensor, group_symmetry(env, group, kind, tuple(joints)))
            x = torch.randn(4, size)
            assert torch.equal((x[:, perm] * sign)[:, perm] * sign, x)


def test_g1_swaps_sides_and_negates_roll_and_yaw() -> None:
    joints = tuple(G1_JOINTS)
    perm, sign = joint_symmetry(LEFT_RIGHT, joints)
    mirrored = {name: (joints[p], s) for name, p, s in zip(joints, perm, sign, strict=True)}
    assert mirrored["left_hip_pitch_joint"] == ("right_hip_pitch_joint", 1.0)
    assert mirrored["right_hip_roll_joint"] == ("left_hip_roll_joint", -1.0)
    assert mirrored["left_hip_yaw_joint"] == ("right_hip_yaw_joint", -1.0)
    assert mirrored["left_knee_joint"] == ("right_knee_joint", 1.0)
    assert mirrored["left_ankle_roll_joint"] == ("right_ankle_roll_joint", -1.0)
    assert mirrored["torso_joint"] == ("torso_joint", -1.0)
    with pytest.raises(ValueError, match="no front_back symmetry"):
        joint_symmetry(FRONT_BACK, joints)


def test_g1_gets_one_mirrored_copy_and_leaves_other_groups_alone() -> None:
    env = fake_env(G1_JOINTS, {"policy": policy_terms(len(G1_JOINTS))})
    n = len(G1_JOINTS)
    obs = TensorDict(
        {"policy": torch.randn(3, 12 + 3 * n), "history": torch.randn(3, 7)}, batch_size=[3]
    )
    obs_aug, actions_aug = compute_symmetric_states(env, obs, torch.randn(3, n))
    assert obs_aug is not None and actions_aug is not None
    assert obs_aug.batch_size[0] == 6 and actions_aug.shape == (6, n)
    assert torch.equal(obs_aug["history"], obs["history"].repeat(2, 1))
    # a +vy, +yaw-rate command mirrors to -vy, -yaw-rate
    assert torch.equal(
        obs_aug["policy"][3:, 9:12], obs["policy"][:, 9:12] * torch.tensor([1.0, -1.0, -1.0])
    )


def test_an_unknown_term_is_refused() -> None:
    env = fake_env(ANYMAL_JOINTS, {"policy": [*policy_terms(12), ("foot_contacts", 4)]})
    with pytest.raises(NotImplementedError, match="policy/foot_contacts"):
        group_symmetry(env, "policy", LEFT_RIGHT, tuple(ANYMAL_JOINTS))
