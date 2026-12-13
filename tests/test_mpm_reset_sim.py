"""Sim test: resetting one env's sand on the shared MPM grid clears its particle stress and leaves the other env's.

Newton 1.6.1 refuses this reset without the patch in `oamt.sand.mpm`. Opt-in: RUN_SIM_TESTS=1 uv run pytest
tests/test_mpm_reset_sim.py
"""

import os

import pytest

if os.environ.get("RUN_SIM_TESTS") != "1":
    pytest.skip("sim test; set RUN_SIM_TESTS=1 to run", allow_module_level=True)

from typing import cast

import gymnasium as gym
import torch
import warp as wp
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_newton.physics.newton_manager import NewtonManager
from isaaclab_tasks.utils import resolve_task_config
from newton._src.solvers.coupled.solver_coupled_proxy import SolverCoupledProxy
from newton.solvers import SolverImplicitMPM

import oamt.tasks  # noqa: F401
from oamt.sand.mdp import reset_sand_history

TASK = "Oamt-Strip-AnymalD"


def test_resetting_one_env_clears_only_its_sand_history() -> None:
    overrides = ["physics=newton_mjwarp", "env.strip.ground=sand", "env.strip.pit_depth=0.1"]
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=overrides)
    env_cfg.scene.num_envs = 2
    with launch_simulation(env_cfg, {}):
        env = cast(ManagerBasedRLEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(10):
            env.step(actions)
        # the MPM solver inside the coupled solver keeps its own states: its input and its output
        root = cast(SolverCoupledProxy, NewtonManager._solver)  # noqa: SLF001
        mpm = next(n for n in root.entry_names() if isinstance(root.solver(n), SolverImplicitMPM))
        world = wp.to_torch(root.solver(mpm).model.particle_world)

        def stress() -> list[torch.Tensor]:
            states = [root.entry_state(mpm, p) for p in ("input", "output")]
            return [wp.to_torch(s.mpm.particle_stress).clone() for s in states]  # ty: ignore[missing-attribute]

        before = stress()
        assert all(float(s[world == w].abs().max()) > 0.0 for s in before for w in (0, 1))

        reset_sand_history(env, torch.tensor([0], device=env.device))

        for b, a in zip(before, stress(), strict=True):
            assert float(a[world == 0].abs().max()) == 0.0
            torch.testing.assert_close(a[world == 1], b[world == 1])
        env.close()
