"""A learned push adversary: a small MLP, one weight vector per env, choosing the push direction and magnitude.

While a push is on, the force is level x max_force x sigmoid(m) along the network's direction (base frame, rotated
to the world), so it never leaves the budget. Inputs: the base's linear and angular velocity and projected gravity,
eps, and the velocity command. The weights are trained by evolution strategies (`train_adversary.py`); a population
evaluates one weight vector per block of envs, a trained adversary broadcasts one vector to every env.
"""

from __future__ import annotations

import torch

IN, HIDDEN, OUT = 13, 16, 4  # outputs: direction (3) and magnitude logit (1)
SIZES = [(IN, HIDDEN), (HIDDEN,), (HIDDEN, OUT), (OUT,)]
NUM_PARAMS = sum(int(torch.tensor(s).prod()) for s in SIZES)


def unflatten(theta: torch.Tensor) -> list[torch.Tensor]:
    """(n, NUM_PARAMS) -> per-env w1 (n, IN, H), b1 (n, H), w2 (n, H, OUT), b2 (n, OUT)."""
    out, i = [], 0
    for s in SIZES:
        k = int(torch.tensor(s).prod())
        out.append(theta[:, i : i + k].reshape(theta.shape[0], *s))
        i += k
    return out


def forward(theta: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-env unit direction (base frame) and magnitude share in [0, 1]."""
    w1, b1, w2, b2 = unflatten(theta)
    h = torch.tanh(torch.bmm(x.unsqueeze(1), w1).squeeze(1) + b1)
    y = torch.bmm(h.unsqueeze(1), w2).squeeze(1) + b2
    direction = y[:, :3] / y[:, :3].norm(dim=1, keepdim=True).clamp(min=1e-6)
    return direction, torch.sigmoid(y[:, 3])


def rotate(quat_xyzw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """V rotated by the quaternion (x, y, z, w)."""
    q = quat_xyzw[:, :3]
    w = quat_xyzw[:, 3:4]
    t = 2 * torch.cross(q, v, dim=1)
    return v + w * t + torch.cross(q, t, dim=1)


def init_theta(scale: float = 0.1, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(NUM_PARAMS, generator=g) * scale
