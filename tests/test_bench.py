"""The registered training tasks: their configs load and fit together, and only RandFriction randomizes friction."""

from typing import cast

import gymnasium as gym
import pytest
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_tasks.utils import load_cfg_from_registry

import oamt.tasks  # noqa: F401  # registers the tasks
from oamt.tasks import mdp as oamt_mdp
from oamt.tiles.env import ISAAC_FRICTION

BENCH = sorted(task for task in gym.registry if task.startswith("Oamt-Bench-"))


@pytest.mark.parametrize("task", BENCH)
def test_the_env_builds_every_group_its_runner_reads(task: str) -> None:
    env = cast(ManagerBasedRLEnvCfg, load_cfg_from_registry(task, "env_cfg_entry_point"))
    runner = cast(RslRlBaseRunnerCfg, load_cfg_from_registry(task, "rsl_rl_cfg_entry_point"))
    built = {name for name, group in vars(env.observations).items() if group is not None}
    assert {group for groups in runner.obs_groups.values() for group in groups} <= built


@pytest.mark.parametrize("robot", ["AnymalD", "G1"])
def test_rough_keeps_isaac_labs_friction_and_rand_friction_draws_it(robot: str) -> None:
    fixed, drawn = [
        cast(
            LocomotionVelocityRoughEnvCfg,
            load_cfg_from_registry(f"Oamt-Bench-{variant}-{robot}", "env_cfg_entry_point"),
        ).events.physics_material
        for variant in ("Rough", "Rough-RandFriction")
    ]
    # the rough tiles' floor gives every contact this friction too
    assert fixed.params["static_friction_range"] == (ISAAC_FRICTION[0],) * 2
    assert fixed.params["dynamic_friction_range"] == (ISAAC_FRICTION[1],) * 2
    assert drawn.func is oamt_mdp.robot_friction


@pytest.mark.parametrize("robot", ["AnymalD", "G1"])
def test_rma_encodes_the_friction_only_where_it_varies(robot: str) -> None:
    fixed, drawn = [
        load_cfg_from_registry(f"Oamt-Bench-{variant}-{robot}", "env_cfg_entry_point")
        for variant in ("Rough-Rma-Adapt", "Rough-RandFriction-Rma-Adapt")
    ]
    assert fixed.observations.env_factors.friction is None  # ty: ignore[missing-attribute]
    assert drawn.observations.env_factors.friction is not None  # ty: ignore[missing-attribute]
