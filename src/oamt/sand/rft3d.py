"""3D resistive force theory (3D-RFT) for granular media (Agarwal, Goldman & Kamrin, PNAS 2023).

As used for legged locomotion by GM-Loco (Kamohara et al., arXiv:2609.10286). Torch only, so it can be tested
without the simulator. Upstream: robotic_world_model `mbrl/sand/rft3d.py` (master, #9).

Stress per unit depth on a surface element with outward normal ``e_n`` moving along ``e_v``::

    alpha = xi * [G_n + min(1, mu |G_n| / |G_t|) G_t],      xi = rho_c g f(mu_int)

with ``G`` the generic stress of :func:`rft_generic`. An element at depth ``|z|`` with area ``dS`` receives
``F = alpha |z| dS``.

Static support: elements that are not rising take their direction from ``v - v_eps e_z``, so a body at rest is carried
as if pressed in. With ``plastic`` (default) rising elements keep their true direction, so the bed never pushes a body
back up; otherwise the bed acts as an undamped spring for motion slower than ``v_eps``.

NOTE: ``v_eps`` is our addition, not part of 3D-RFT: Agarwal et al. define the force only for moving elements. The
GM-Loco authors' code
(https://github.com/jnskkmhr/IsaacLab/blob/ral26_gm_loco/source/isaaclab_tasks/isaaclab_tasks/manager_based/soft_contact/_impl/soft_contact_model_torch.py,
``RFT_3D._eval_contacts``) instead treats a body at rest as rising, and also skips the leading-edge check (SI Step 3)
and flips the lateral force sign (``sign_ft``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch

GRAVITY = 9.81


def f_mu(mu_int: torch.Tensor | float) -> torch.Tensor | float:
    """Media scaling function f(mu_int), dimensionless."""
    return 894.0 * mu_int**3 - 386.0 * mu_int**2 + 89.0 * mu_int


def xi_coefficient(
    rho_c: torch.Tensor | float, mu_int: torch.Tensor | float
) -> torch.Tensor | float:
    """Media scaling coefficient xi = rho_c g f(mu_int) [N/m^3]."""
    return rho_c * GRAVITY * f_mu(mu_int)


@dataclass
class SurfaceGrid:
    points: torch.Tensor
    """Element centres in the body frame [P, 3] [m]."""
    normals: torch.Tensor
    """Outward unit normals in the body frame [P, 3]."""
    areas: torch.Tensor
    """Element areas [P] [m^2]."""


def box_surface_grid(
    box_min: tuple[float, float, float], box_max: tuple[float, float, float], per_face: int = 5
) -> SurfaceGrid:
    """``per_face x per_face`` elements on each of the six faces of an axis-aligned box."""
    lo = torch.tensor(box_min, dtype=torch.float)
    hi = torch.tensor(box_max, dtype=torch.float)
    size = hi - lo
    n = per_face
    pts, nrm, area = [], [], []
    for axis in range(3):
        a, b = [k for k in range(3) if k != axis]
        ca = lo[a] + (torch.arange(n) + 0.5) * size[a] / n
        cb = lo[b] + (torch.arange(n) + 0.5) * size[b] / n
        ga, gb = torch.meshgrid(ca, cb, indexing="ij")
        for sign, value in ((-1.0, lo[axis]), (1.0, hi[axis])):
            p = torch.zeros(n * n, 3)
            p[:, axis] = value
            p[:, a] = ga.flatten()
            p[:, b] = gb.flatten()
            normal = torch.zeros(n * n, 3)
            normal[:, axis] = sign
            pts.append(p)
            nrm.append(normal)
            area.append(torch.full((n * n,), float(size[a] * size[b]) / (n * n)))
    return SurfaceGrid(torch.cat(pts), torch.cat(nrm), torch.cat(area))


def sphere_surface_grid(radius: float, num_points: int = 64) -> SurfaceGrid:
    """``num_points`` equal-area elements on a sphere at the body origin (Fibonacci lattice)."""
    i = torch.arange(num_points, dtype=torch.float) + 0.5
    z = 1.0 - 2.0 * i / num_points
    r = torch.sqrt(1.0 - z**2)
    phi = math.pi * (3.0 - math.sqrt(5.0)) * i
    normals = torch.stack((r * torch.cos(phi), r * torch.sin(phi), z), dim=-1)
    return SurfaceGrid(
        radius * normals, normals, torch.full((num_points,), 4.0 * math.pi * radius**2 / num_points)
    )


# Table S3 of Agarwal et al. 2023: columns (c1, c2, c3), rows in the order of :func:`_basis`.
RFT_COEFFICIENTS = (
    (0.00212, -0.06796, -0.02634),
    (-0.02320, -0.10941, -0.03436),
    (-0.20890, 0.04725, 0.45256),
    (-0.43083, -0.06914, 0.00835),
    (-0.00259, -0.05835, 0.02553),
    (0.48872, -0.65880, -1.31290),
    (-0.00415, -0.11985, -0.05532),
    (0.07204, -0.25739, 0.06790),
    (-0.02750, -0.26834, -0.16404),
    (-0.08772, 0.02692, 0.02287),
    (0.01992, -0.00736, 0.02927),
    (-0.45961, 0.63758, 0.95406),
    (0.40799, 0.08997, -0.00131),
    (-0.10107, 0.21069, -0.11028),
    (-0.06576, 0.04748, 0.01487),
    (0.05664, 0.20406, -0.02730),
    (-0.09269, 0.18519, 0.10911),
    (0.01892, 0.04934, -0.04097),
    (0.01033, 0.13527, 0.07881),
    (0.15120, -0.33207, -0.27519),
)


@functools.lru_cache
def _coefficients(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(RFT_COEFFICIENTS, dtype=dtype, device=device)


def characteristic_angles(
    e_n: torch.Tensor, e_v: torch.Tensor, eps: float = 1.0e-9
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Velocity-aligned basis and characteristic angles (Agarwal et al. 2023 SI Sec. S7).

    Returns ``(beta, gamma, psi, e_r, e_t)`` with ``e_r`` the horizontal direction of motion (for vertical motion: the
    horizontal direction of the normal, else world x) and ``e_t = e_z x e_r``. The angles describe ``n'``, the
    downward-pointing one of ``+-e_n``, and ``e_v``::

        n'  = sin(beta) cos(psi) e_r + sin(beta) sin(psi) e_t - cos(beta) e_z
        e_v = cos(gamma) e_r - sin(gamma) e_z

    with beta, gamma, psi in [-pi/2, pi/2].
    """
    v_h = e_v[..., :2]
    v_h_norm = torch.linalg.norm(v_h, dim=-1, keepdim=True)
    n_h = e_n[..., :2]
    n_h_norm = torch.linalg.norm(n_h, dim=-1, keepdim=True)
    x_axis = torch.zeros_like(v_h)
    x_axis[..., 0] = 1.0
    fallback = torch.where(n_h_norm > 1.0e-6, n_h / n_h_norm.clamp(min=eps), x_axis)
    r_h = torch.where(v_h_norm > 1.0e-6, v_h / v_h_norm.clamp(min=eps), fallback)
    zeros = torch.zeros_like(r_h[..., :1])
    e_r = torch.cat((r_h, zeros), dim=-1)
    e_t = torch.cat((-r_h[..., 1:2], r_h[..., 0:1], zeros), dim=-1)
    gamma = torch.atan2(-e_v[..., 2], (e_v * e_r).sum(-1))
    n_r = (e_n * e_r).sum(-1)
    n_t = (e_n * e_t).sum(-1)
    n_z = torch.where(
        e_n[..., 2].abs() < 1.0e-6, 0.0, e_n[..., 2]
    )  # upright faces: no branch flip from noise
    flip = torch.where(n_r < 0.0, -1.0, 1.0)
    n_r, n_t, n_z = n_r * flip, n_t * flip, n_z * flip
    beta = -torch.acos(torch.clamp(n_z, -1.0, 1.0)) + math.pi * (n_z < 0.0).float()
    psi = torch.where(torch.hypot(n_r, n_t) > 1.0e-6, torch.atan2(n_t, n_r), torch.zeros_like(n_r))
    return beta, gamma, psi, e_r, e_t


def _basis(p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
    """The 20 third-degree monomials of Table S3, stacked on the last dim."""
    # fmt: off
    return torch.stack(
        (torch.ones_like(p1), p1, p2, p3, p1**2, p2**2, p3**2, p1 * p2, p2 * p3, p3 * p1, p1**3, p2**3, p3**3,
         p1 * p2**2, p2 * p1**2, p2 * p3**2, p3 * p2**2, p3 * p1**2, p1 * p3**2, p1 * p2 * p3),
        dim=-1,
    )
    # fmt: on


def rft_generic(e_n: torch.Tensor, e_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Generic (media-independent) 3D-RFT stress G [..., 3] and the reflected normal n' [..., 3], world frame."""
    beta, gamma, psi, e_r, e_t = characteristic_angles(e_n, e_v)
    sb, cb = torch.sin(beta), torch.cos(beta)
    p3 = torch.cos(psi) * torch.cos(gamma) * sb + torch.sin(gamma) * cb
    c = _basis(torch.sin(gamma), cb, p3) @ _coefficients(beta.device, beta.dtype)
    c1, c2, c3 = c.unbind(-1)
    g_r = c1 * sb * torch.cos(psi) + c2 * torch.cos(gamma)
    g_t = c1 * sb * torch.sin(psi)
    g_z = -c1 * cb - c2 * torch.sin(gamma) - c3
    e_z = torch.zeros_like(e_r)
    e_z[..., 2] = 1.0
    g = g_r.unsqueeze(-1) * e_r + g_t.unsqueeze(-1) * e_t + g_z.unsqueeze(-1) * e_z
    n_ref = (sb * torch.cos(psi)).unsqueeze(-1) * e_r + (sb * torch.sin(psi)).unsqueeze(-1) * e_t
    n_ref = n_ref - cb.unsqueeze(-1) * e_z
    return g, n_ref


def rft_alpha(
    e_n: torch.Tensor,
    vel: torch.Tensor,
    xi: torch.Tensor | float,
    mu: torch.Tensor | float,
    v_eps: float = 0.03,
    plastic: bool = True,
) -> torch.Tensor:
    """3D-RFT stress per unit depth on surface elements [..., 3] [N/m^3] (force on the body, world frame).

    Args:
        e_n: Outward unit normals [..., 3].
        vel: Element velocities [..., 3] [m/s].
        xi: Media scaling coefficient [N/m^3], broadcastable to [...].
        mu: Intruder-grain surface friction, broadcastable to [...].
        v_eps, plastic: Static support, see the module docstring.
    """
    v = vel.clone()
    v[..., 2] = torch.where((v[..., 2] > 0.0) & plastic, v[..., 2], v[..., 2] - v_eps)
    e_v = v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1.0e-9)
    g, n_ref = rft_generic(e_n, e_v)
    g_n = (g * n_ref).sum(-1, keepdim=True) * n_ref
    g_t = g - g_n
    mu = torch.as_tensor(mu, dtype=g.dtype, device=g.device).unsqueeze(-1)
    g_t_norm = torch.linalg.norm(g_t, dim=-1, keepdim=True).clamp(min=1.0e-9)
    ratio = (mu * torch.linalg.norm(g_n, dim=-1, keepdim=True) / g_t_norm).clamp(max=1.0)
    xi = torch.as_tensor(xi, dtype=g.dtype, device=g.device).unsqueeze(-1)
    alpha = xi * (g_n + ratio * g_t)
    # only leading elements (moving into the media) carry stress
    leading = ((e_n * e_v).sum(-1, keepdim=True) >= 0.0).to(alpha.dtype)
    return alpha * leading
