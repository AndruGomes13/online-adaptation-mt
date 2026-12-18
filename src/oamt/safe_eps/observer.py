"""Estimates of the external force on the robot and its safety margin, from the robot's state alone (plain torch).

The momentum observer uses the linear momentum P of the whole robot, dP/dt = m g + F_contact + F_ext, with the
contact force F_contact measured at the feet (and any other body touching the ground). Its residual

    r_k = K (P_k - P_0 - sum_j (m g + F_contact,j + r_{j-1}) dt)

follows F_ext through a first-order lag of time constant 1 / K, without differentiating the velocity. The robot's
masses are the nominal ones, so a payload shows up as an external force, as it should.
"""

from __future__ import annotations

import math

import torch

GRAVITY = torch.tensor([0.0, 0.0, -9.81])


class MomentumObserver:
    """One observer per env; `reset` restarts it at the current momentum."""

    def __init__(self, num_envs: int, mass: torch.Tensor | float, gain: float = 25.0) -> None:
        self.gain = gain
        self.mass = torch.as_tensor(mass, dtype=torch.float32).reshape(-1, 1)  # (n or 1, 1)
        self.p0 = torch.zeros(num_envs, 3)
        self.integral = torch.zeros(num_envs, 3)
        self.residual = torch.zeros(num_envs, 3)

    def to(self, device: torch.device | str) -> MomentumObserver:
        for name in ("mass", "p0", "integral", "residual"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def reset(self, env_ids: torch.Tensor | slice, momentum: torch.Tensor) -> None:
        self.p0[env_ids] = momentum[env_ids]
        self.integral[env_ids] = 0.0
        self.residual[env_ids] = 0.0

    def update(
        self, momentum: torch.Tensor, contact_force: torch.Tensor, dt: float
    ) -> torch.Tensor:
        """The external force [N] (num_envs, 3) after a step of `dt` with mean contact force `contact_force`."""
        weight = self.mass * GRAVITY.to(momentum.device)
        self.integral += (weight + contact_force + self.residual) * dt
        self.residual = self.gain * (momentum - self.p0 - self.integral)
        return self.residual


def tilt(projected_gravity_b: torch.Tensor) -> torch.Tensor:
    """Angle [rad] of the base's z axis from the vertical."""
    return torch.acos((-projected_gravity_b[:, 2]).clamp(-1.0, 1.0))


def margin(
    tilt_rad: torch.Tensor,
    height: torch.Tensor,
    max_tilt: float = math.radians(50.0),
    nominal_height: float = 0.55,
    min_height: float = 0.25,
) -> torch.Tensor:
    """1 when upright at the nominal base height above the feet, 0 at either limit (and below 0 past it)."""
    by_tilt = 1.0 - tilt_rad / max_tilt
    by_height = (height - min_height) / (nominal_height - min_height)
    return torch.minimum(by_tilt, by_height.clamp(max=1.0))
