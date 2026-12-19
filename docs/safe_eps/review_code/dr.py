"""eps as a domain-randomization range scale (peer check): the robot's friction range grows with the eps it reads.

eps = 0: Isaac Lab's fixed 0.8 / 0.6 (static / dynamic). eps = 1: static 0.2-1.2, dynamic 0.2-1.0 (at most the
static). An interval event redraws a robot's friction whenever its eps changes (the eps command redraws eps at reset
and within episodes), so the event never reads a stale eps. The force budget's pushes are off (magnitude 0); Isaac Lab's own
velocity pushes are back, as in the benchmark base. PhysX only, like `oamt.tasks.mdp.robot_friction`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.velocity_env_cfg import EventsCfg

from oamt.safe_eps.disturbance import EpsilonCommand
from oamt.safe_eps.tasks import EpsRoughFixedFrictionEnvCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

NOMINAL = (0.8, 0.6)
STATIC_SPAN = (0.6, 0.4)  # below / above the nominal static at eps = 1
DYNAMIC_SPAN = (0.4, 0.4)


class eps_friction(ManagerTermBase):  # noqa: N801
    def __init__(self, cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        n = env.num_envs
        self.static = torch.full((n,), NOMINAL[0], device=env.device)
        self.dynamic = torch.full((n,), NOMINAL[1], device=env.device)
        self.last_eps = torch.full((n,), -1.0, device=env.device)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
        import warp as wp  # noqa: PLC0415
        from isaaclab_ov import tensor_types as ovphysx_tt  # noqa: PLC0415

        eps = cast(EpsilonCommand, env.command_manager.get_term("eps")).eps
        ids = (eps != self.last_eps).nonzero().flatten()
        if ids.numel() == 0:
            return
        e = eps[ids]
        u = torch.rand(len(ids), device=self.device)
        self.static[ids] = NOMINAL[0] - STATIC_SPAN[0] * e + u * (STATIC_SPAN[0] + STATIC_SPAN[1]) * e
        u = torch.rand(len(ids), device=self.device)
        dyn = NOMINAL[1] - DYNAMIC_SPAN[0] * e + u * (DYNAMIC_SPAN[0] + DYNAMIC_SPAN[1]) * e
        self.dynamic[ids] = torch.minimum(dyn, self.static[ids])
        self.last_eps[ids] = eps[ids]
        kind = ovphysx_tt.SHAPE_FRICTION_AND_RESTITUTION  # ty: ignore[possibly-missing-attribute]
        materials = wp.to_torch(self.robot.root_view.get_attribute(kind)).clone()
        dev = materials.device
        materials[ids.to(dev), :, 0] = self.static[ids].to(dev).unsqueeze(-1)
        materials[ids.to(dev), :, 1] = self.dynamic[ids].to(dev).unsqueeze(-1)
        self.robot.root_view.set_attribute(
            kind,
            wp.from_torch(materials.contiguous(), dtype=wp.float32),
            indices=wp.from_torch(torch.arange(env.num_envs, device=dev, dtype=torch.int32)),
        )


def friction_now(env: ManagerBasedEnv) -> torch.Tensor:
    """The critic's privileged friction: static and dynamic, centred on the nominal."""
    term = cast(eps_friction, env.event_manager.get_term_cfg("eps_friction").func)
    return torch.stack([term.static - NOMINAL[0], term.dynamic - NOMINAL[1]], dim=-1)


@configclass
class EpsDRRoughEnvCfg(EpsRoughFixedFrictionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.eps.magnitude = (0.0, 0.0)  # ty: ignore[unresolved-attribute]  # no force pushes (max_force stays the normaliser)
        self.events.push_robot = EventsCfg().push_robot  # Isaac Lab's pushes back
        # Isaac Lab's material event sets the robot to 1.0 x the ground (multiply): ours overrides it per robot
        self.events.eps_friction = EventTerm(  # ty: ignore[unresolved-attribute]
            func=eps_friction,  # ty: ignore[invalid-argument-type]
            mode="interval",
            interval_range_s=(0.0, 0.0),
            is_global_time=True,
        )
        self.observations.env_factors.friction = ObsTerm(func=friction_now)  # ty: ignore[unresolved-attribute]
