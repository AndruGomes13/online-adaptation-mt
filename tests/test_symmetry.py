"""Symmetry augmentation: the G1's joint mirror and mirrored copy, and the height map flipped with the mirrors."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import torch
from isaaclab_tasks.core.velocity.mdp.symmetry import anymal
from tensordict import TensorDict

from oamt.tasks.perception import (
    GRID_RESOLUTION,
    GRID_SIZE,
    anymal_symmetric_states,
    g1_symmetric_states,
    grid_points,
)
from oamt.tasks.symmetry import compute_symmetric_states, joint_symmetry

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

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
POLICY_TERMS = [
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
    *((term, len(G1_JOINTS)) for term in ("joint_pos", "joint_vel", "actions")),
]


def fake_env() -> "ManagerBasedRLEnv":
    """The parts of an env that `compute_symmetric_states` reads."""
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(joint_names=G1_JOINTS)},
        observation_manager=SimpleNamespace(
            active_terms={"policy": [name for name, _ in POLICY_TERMS]},
            group_obs_term_dim={"policy": [(size,) for _, size in POLICY_TERMS]},
        ),
    )
    env.unwrapped = env
    return cast("ManagerBasedRLEnv", env)


def test_g1_swaps_sides_and_negates_roll_and_yaw() -> None:
    joints = tuple(G1_JOINTS)
    perm, sign = joint_symmetry(joints)
    mirrored = {name: (joints[p], s) for name, p, s in zip(joints, perm, sign, strict=True)}
    assert mirrored["left_hip_pitch_joint"] == ("right_hip_pitch_joint", 1.0)
    assert mirrored["right_hip_roll_joint"] == ("left_hip_roll_joint", -1.0)
    assert mirrored["left_hip_yaw_joint"] == ("right_hip_yaw_joint", -1.0)
    assert mirrored["left_knee_joint"] == ("right_knee_joint", 1.0)
    assert mirrored["left_ankle_roll_joint"] == ("right_ankle_roll_joint", -1.0)
    assert mirrored["torso_joint"] == ("torso_joint", -1.0)
    assert mirrored["left_zero_joint"] == ("right_zero_joint", 1.0)
    assert mirrored["left_one_joint"] == ("right_one_joint", -1.0)


def test_g1_gets_one_mirrored_copy_and_leaves_other_groups_alone() -> None:
    n = len(G1_JOINTS)
    obs = TensorDict(
        {"policy": torch.randn(3, 12 + 3 * n), "history": torch.randn(3, 7)}, batch_size=[3]
    )
    actions = torch.randn(3, n)
    obs_aug, actions_aug = compute_symmetric_states(fake_env(), obs, actions)
    assert obs_aug is not None and actions_aug is not None
    assert obs_aug.batch_size[0] == 6 and actions_aug.shape == (6, n)
    assert torch.equal(obs_aug["history"], obs["history"].repeat(2, 1))
    # a +vy, +yaw-rate command mirrors to -vy, -yaw-rate
    assert torch.equal(
        obs_aug["policy"][3:, 9:12], obs["policy"][:, 9:12] * torch.tensor([1.0, -1.0, -1.0])
    )
    # the left hip roll of each joint block (positions, velocities, last actions) and of the actions
    left, right = G1_JOINTS.index("left_hip_roll_joint"), G1_JOINTS.index("right_hip_roll_joint")
    for start in (12, 12 + n, 12 + 2 * n):
        assert torch.equal(obs_aug["policy"][3:, start + left], -obs["policy"][:, start + right])
    assert torch.equal(actions_aug[3:, left], -actions[:, right])


def test_the_perceptive_g1_flips_the_height_map_left_right() -> None:
    x, y, _ = grid_points(GRID_SIZE, GRID_RESOLUTION, "cpu").T
    n = len(G1_JOINTS)
    obs = TensorDict(
        {"policy": torch.randn(1, 12 + 3 * n), "perception": (x + 10 * y)[None]}, batch_size=[1]
    )
    obs_aug, _ = g1_symmetric_states(fake_env(), obs)
    assert obs_aug is not None
    assert torch.allclose(obs_aug["perception"][1], x - 10 * y)  # the point at (x, y) reads (x, -y)


def test_the_perceptive_anymal_matches_isaac_lab_with_the_height_map_as_its_height_scan() -> None:
    joints = [
        f"{side}{end}_{joint}" for side in "LR" for end in "FH" for joint in ("HAA", "HFE", "KFE")
    ]

    def env(policy_terms: list[str]) -> "ManagerBasedRLEnv":
        robot = SimpleNamespace(joint_names=joints)
        manager = SimpleNamespace(active_terms={"policy": policy_terms})
        fake = SimpleNamespace(scene={"robot": robot}, observation_manager=manager)
        fake.unwrapped = fake
        return cast("ManagerBasedRLEnv", fake)

    policy, scan, actions = torch.randn(5, 48), torch.randn(5, 187), torch.randn(5, 12)
    obs = TensorDict({"policy": policy, "perception": scan}, batch_size=[5])
    obs_aug, actions_aug = anymal_symmetric_states(env(["joint_pos"]), obs, actions)
    expected_obs, expected_actions = anymal.compute_symmetric_states(
        env(["height_scan"]), TensorDict({"policy": torch.cat([policy, scan], 1)}, [5]), actions
    )
    assert obs_aug is not None
    assert torch.equal(
        torch.cat([obs_aug["policy"], obs_aug["perception"]], 1), expected_obs["policy"]
    )
    assert torch.equal(actions_aug, expected_actions)
