"""Manager terms for a scene with MPM sand (`oamt.sand.mpm.add_sand`): its reset event and its divergence."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import warp as wp
from isaaclab_newton.physics import reset_mpm_solver_state
from newton import StateFlags

from oamt.newton_sim import newton_backend
from oamt.sand.mpm import SAND_NAME, sand_diverged

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData


def reset_sand_history(env: ManagerBasedEnv, env_ids: torch.Tensor | slice) -> None:
    """Reset event: the MPM solver history of the resetting envs; nothing in a scene without sand.

    The asset reset (which Isaac Lab runs before reset events) restores the particles but not the solver history,
    and sand with stale history blows up a few steps later. Only those envs reset (Newton's per-world MPM reset
    needs `separate_worlds`), and only the particle history: resetting all state would
    also send the coupled rigid bodies (a robot's joints) back to the model defaults (#26).
    """
    if SAND_NAME not in env.scene.deformable_objects:
        return
    selected = torch.zeros(env.num_envs + 1, dtype=torch.bool, device=env.device)
    selected[:-1][env_ids] = True  # the last entry, the global objects, stays False
    mask = wp.from_torch(selected)
    reset_mpm_solver_state(newton_backend(), world_mask=mask, flags=StateFlags.PARTICLE)


def sand_blew_up(env: ManagerBasedEnv) -> torch.Tensor:
    """Per env, whether its sand blew up (`sand_diverged`); all False in a scene without sand."""
    sand = env.scene.deformable_objects.get(SAND_NAME)
    if sand is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    particles = cast("MPMObjectData", sand.data)
    pos = particles.particle_pos_w.torch - env.scene.env_origins[:, None, :]
    return sand_diverged(pos, particles.particle_vel_w.torch)
