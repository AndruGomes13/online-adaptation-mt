"""Warp kernels of the 3D-RFT sand: where the sand is, and its wrench on the bodies.

`rft_stress` mirrors the torch reference `oamt.sand.rft3d.rft_alpha`. The wrench kernels run one thread per (env,
surface element); an element above the sand returns at once.

The sand is a flat bed per env (`SandGeometry.tiled == 0`) or the pits of a terrain tile grid (`tiled == 1`), whose
surface is at z = 0: per tile a sand depth (0: no sand) and a rigid rim `rim` wide inside its edges. Rows index x,
columns y, from (`x_min`, `y_min`); points off the grid find no sand.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import warp as wp

from oamt.sand.rft3d import RFT_COEFFICIENTS

Vec20 = wp.types.vector(length=20, dtype=float)
Coefficients = wp.types.matrix(shape=(20, 3), dtype=float)
COEFFICIENTS = wp.constant(Coefficients(*[c for row in RFT_COEFFICIENTS for c in row]))


@wp.struct
class SandGeometry:
    tiled: int
    env_surface_z: wp.array[float]  # flat bed: world surface height per env [m]
    env_depth: wp.array[float]  # flat bed: sand depth per env [m] (0: none)
    tile_depth: wp.array2d[float]  # tiles: sand depth per tile [m] (0: none)
    x_min: float
    y_min: float
    tile_x: float
    tile_y: float
    rim: float


@dataclass
class SandTiles:
    """Sand pits in the tiles of a terrain grid, their surface at z = 0; lengths in m."""

    depth: torch.Tensor  # (num_rows, num_cols), 0 on the tiles without sand
    x_min: float  # world corner of the grid
    y_min: float
    tile_size: tuple[float, float]
    rim: float  # rigid ground inside each tile's edges

    def geometry(self) -> SandGeometry:
        """The kernels' view of the tiles; it shares `depth`, which must stay contiguous."""
        geo = SandGeometry()
        geo.tiled = 1
        geo.env_surface_z = geo.env_depth = wp.zeros(1, dtype=float, device=str(self.depth.device))
        geo.tile_depth = wp.from_torch(self.depth)
        geo.x_min, geo.y_min = self.x_min, self.y_min
        geo.tile_x, geo.tile_y = self.tile_size
        geo.rim = self.rim
        return geo


def bed_geometry(surface_z: torch.Tensor, depth: torch.Tensor) -> SandGeometry:
    """A flat bed per env, at `surface_z` and `depth` deep [num_envs]; it shares both tensors."""
    geo = SandGeometry()
    geo.tiled = 0
    geo.env_surface_z = wp.from_torch(surface_z)
    geo.env_depth = wp.from_torch(depth)
    geo.tile_depth = wp.zeros((1, 1), dtype=float, device=str(depth.device))
    geo.x_min = geo.y_min = 0.0
    geo.tile_x = geo.tile_y = 1.0
    geo.rim = 0.0
    return geo


@wp.func
def sand_column(geo: SandGeometry, env: int, p: wp.vec3) -> wp.vec2:
    """(surface height, sand depth) of the sand under world point `p`; depth 0 where there is none."""
    if geo.tiled == 0:
        return wp.vec2(geo.env_surface_z[env], geo.env_depth[env])
    u = (p[0] - geo.x_min) / geo.tile_x
    v = (p[1] - geo.y_min) / geo.tile_y
    if u < 0.0 or v < 0.0:
        return wp.vec2(0.0, 0.0)
    row = int(u)
    col = int(v)
    if row >= geo.tile_depth.shape[0] or col >= geo.tile_depth.shape[1]:
        return wp.vec2(0.0, 0.0)
    du = wp.min(u - float(row), float(row + 1) - u) * geo.tile_x
    dv = wp.min(v - float(col), float(col + 1) - v) * geo.tile_y
    if du < geo.rim or dv < geo.rim:
        return wp.vec2(0.0, 0.0)
    return wp.vec2(0.0, geo.tile_depth[row, col])


@wp.func
def rft_stress(
    e_n: wp.vec3, vel: wp.vec3, xi: float, mu: float, v_eps: float, plastic: int
) -> wp.vec3:
    """3D-RFT stress per unit depth on one element [N/m^3]; `oamt.sand.rft3d.rft_alpha`."""
    v = vel
    if not (v[2] > 0.0 and plastic != 0):
        v = wp.vec3(v[0], v[1], v[2] - v_eps)
    e_v = v / wp.max(wp.length(v), 1.0e-9)
    # only leading elements (moving into the media) carry stress
    if wp.dot(e_n, e_v) < 0.0:
        return wp.vec3(0.0)

    # rft3d.characteristic_angles
    v_h_norm = wp.sqrt(e_v[0] * e_v[0] + e_v[1] * e_v[1])
    n_h_norm = wp.sqrt(e_n[0] * e_n[0] + e_n[1] * e_n[1])
    rx, ry = float(1.0), float(0.0)  # noqa: UP018  # Warp variables, not constants
    if v_h_norm > 1.0e-6:
        rx, ry = e_v[0] / v_h_norm, e_v[1] / v_h_norm
    elif n_h_norm > 1.0e-6:
        rx, ry = e_n[0] / n_h_norm, e_n[1] / n_h_norm
    e_r = wp.vec3(rx, ry, 0.0)
    e_t = wp.vec3(-ry, rx, 0.0)
    gamma = wp.atan2(-e_v[2], wp.dot(e_v, e_r))
    n_r = wp.dot(e_n, e_r)
    n_t = wp.dot(e_n, e_t)
    n_z = e_n[2]
    if wp.abs(n_z) < 1.0e-6:  # upright faces: no branch flip from noise
        n_z = 0.0
    if n_r < 0.0:
        n_r, n_t, n_z = -n_r, -n_t, -n_z
    beta = -wp.acos(wp.clamp(n_z, -1.0, 1.0))
    if n_z < 0.0:
        beta += wp.pi
    psi = float(0.0)  # noqa: UP018
    if wp.sqrt(n_r * n_r + n_t * n_t) > 1.0e-6:
        psi = wp.atan2(n_t, n_r)

    # rft3d.rft_generic
    sb, cb = wp.sin(beta), wp.cos(beta)
    sg, cg = wp.sin(gamma), wp.cos(gamma)
    sp, cp = wp.sin(psi), wp.cos(psi)
    p1, p2, p3 = sg, cb, cp * cg * sb + sg * cb
    # fmt: off
    basis = Vec20(
        1.0, p1, p2, p3, p1 * p1, p2 * p2, p3 * p3, p1 * p2, p2 * p3, p3 * p1, p1 * p1 * p1, p2 * p2 * p2, p3 * p3 * p3,
        p1 * p2 * p2, p2 * p1 * p1, p2 * p3 * p3, p3 * p2 * p2, p3 * p1 * p1, p1 * p3 * p3, p1 * p2 * p3,
    )
    # fmt: on
    c1, c2, c3 = float(0.0), float(0.0), float(0.0)  # noqa: UP018
    for k in range(20):
        c1 += basis[k] * COEFFICIENTS[k, 0]
        c2 += basis[k] * COEFFICIENTS[k, 1]
        c3 += basis[k] * COEFFICIENTS[k, 2]
    e_z = wp.vec3(0.0, 0.0, 1.0)
    g = (c1 * sb * cp + c2 * cg) * e_r + (c1 * sb * sp) * e_t + (-c1 * cb - c2 * sg - c3) * e_z
    n_ref = (sb * cp) * e_r + (sb * sp) * e_t - cb * e_z

    # rft3d.rft_alpha
    g_n = wp.dot(g, n_ref) * n_ref
    g_t = g - g_n
    ratio = wp.min(mu * wp.length(g_n) / wp.max(wp.length(g_t), 1.0e-9), 1.0)
    return xi * (g_n + ratio * g_t)


@wp.kernel
def rft_wrench(
    geo: SandGeometry,
    xi: wp.array[float],  # per env [N/m^3]
    mu: wp.array[float],  # per env
    v_eps: float,
    plastic: int,
    body_pos: wp.array2d[wp.vec3],  # link origins, world frame, (envs, asset bodies)
    body_quat: wp.array2d[wp.quat],
    body_lin_vel: wp.array2d[wp.vec3],  # of the link origins
    body_ang_vel: wp.array2d[wp.vec3],
    body_com: wp.array2d[wp.vec3],  # centres of mass, world frame
    elem_body: wp.array[int],  # per element: its body, as an index into `body_ids` and the outputs
    body_ids: wp.array[int],  # asset body index of each sand body
    points: wp.array[wp.vec3],  # element centres, body frame
    normals: wp.array[wp.vec3],  # outward unit normals, body frame
    areas: wp.array[float],
    force: wp.array2d[wp.vec3],  # out, added to: per (env, sand body), world frame [N]
    torque: wp.array2d[wp.vec3],  # out, added to: about the body's CoM [N m]
) -> None:
    env, e = wp.tid()
    b = elem_body[e]
    body = body_ids[b]
    q = body_quat[env, body]
    r = wp.quat_rotate(q, points[e])
    p = body_pos[env, body] + r
    column = sand_column(geo, env, p)
    depth = column[0] - p[2]
    if column[1] <= 0.0 or depth <= 0.0:
        return
    n = wp.quat_rotate(q, normals[e])
    vel = body_lin_vel[env, body] + wp.cross(body_ang_vel[env, body], r)
    f = rft_stress(n, vel, xi[env], mu[env], v_eps, plastic) * (depth * areas[e])
    wp.atomic_add(force, env, b, f)
    wp.atomic_add(torque, env, b, wp.cross(p - body_com[env, body], f))


@wp.kernel
def sand_under(
    geo: SandGeometry,
    points: wp.array2d[wp.vec3],  # world frame, (envs, points)
    surface_z: wp.array2d[float],  # out: the sand surface's height (0 where there is no sand)
    depth: wp.array2d[float],  # out: the sand's depth (0: none)
) -> None:
    env, i = wp.tid()
    column = sand_column(geo, env, points[env, i])
    surface_z[env, i] = column[0]
    depth[env, i] = column[1]


def launch(
    kernel: wp.Kernel,
    dim: tuple[int, ...],
    inputs: Sequence[object],
    outputs: Sequence[object],
    device: torch.device,
) -> None:
    """`wp.launch` on torch's current stream, so that it orders with the torch ops around it."""
    stream = None if device.type == "cpu" else wp.stream_from_torch(device)
    wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device=str(device), stream=stream)


def query(geo: SandGeometry, points_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The sand under world points (envs, M, 3): its surface height and its depth, each (envs, M), 0 off the sand."""
    surface = torch.zeros(points_w.shape[:2], device=points_w.device)
    depth = torch.zeros_like(surface)
    launch(
        sand_under,
        tuple(surface.shape),
        [geo, wp.from_torch(points_w.contiguous(), dtype=wp.vec3)],
        [wp.from_torch(surface), wp.from_torch(depth)],
        points_w.device,
    )
    return surface, depth


# Elastoplastic 3D-RFT. Pure 3D-RFT flips its force with the sign of the velocity, so applied explicitly per substep
# to a light link (a ~0.3 kg foot) it chatters. Here each sand body keeps an anchor in the sand. With u = p - anchor
# (p the CoM) and d = u / |u|, the wrench is lambda W(d): W(d) the 3D-RFT wrench (force F(d)) for motion along d,
# r = -F(d) . d the resistance to it, lambda = min(1, K |u| / r). Below r the sand is a spring of stiffness K; at r
# it yields and the anchor follows the body. A viscous drag -C v, capped at r, damps the spring's oscillation below
# yield; it also acts while the sand yields, adding up to r to F(d).


@wp.func
def anchor_direction(com: wp.vec3, anchor: wp.vec3) -> wp.vec3:
    """d, straight down for a body on its anchor."""
    u = com - anchor
    n = wp.length(u)
    if n <= 1.0e-7:
        return wp.vec3(0.0, 0.0, -1.0)
    return u / n


@wp.kernel
def rft_yield(
    geo: SandGeometry,
    xi: wp.array[float],
    mu: wp.array[float],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
    body_com: wp.array2d[wp.vec3],
    elem_body: wp.array[int],
    body_ids: wp.array[int],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    areas: wp.array[float],
    anchor: wp.array2d[wp.vec3],  # (envs, sand bodies); F(d) of a body without one is discarded
    force: wp.array2d[wp.vec3],  # out, added to: F(d)
    torque: wp.array2d[wp.vec3],  # out, added to: its moment about the CoM
    submerged: wp.array2d[wp.int32],  # out, added to: the body's elements below the surface
) -> None:
    env, e = wp.tid()
    b = elem_body[e]
    body = body_ids[b]
    q = body_quat[env, body]
    p = body_pos[env, body] + wp.quat_rotate(q, points[e])
    column = sand_column(geo, env, p)
    depth = column[0] - p[2]
    if column[1] <= 0.0 or depth <= 0.0:
        return
    wp.atomic_add(submerged, env, b, 1)
    com = body_com[env, body]
    d = anchor_direction(com, anchor[env, b])
    n = wp.quat_rotate(q, normals[e])
    f = rft_stress(n, d, xi[env], mu[env], 0.0, 1) * (depth * areas[e])
    wp.atomic_add(force, env, b, f)
    wp.atomic_add(torque, env, b, wp.cross(p - com, f))


@wp.kernel
def elastoplastic_update(
    body_com: wp.array2d[wp.vec3],
    body_com_vel: wp.array2d[wp.vec3],
    body_ids: wp.array[int],
    stiffness: float,  # K [N/m]
    damping: float,  # C [N s/m]
    submerged: wp.array2d[wp.int32],
    anchor: wp.array2d[wp.vec3],  # in and out
    active: wp.array2d[wp.int32],  # in and out
    force: wp.array2d[wp.vec3],  # in: F(d); out: the sand's force
    torque: wp.array2d[wp.vec3],  # in: its moment; out: the sand's moment
) -> None:
    env, b = wp.tid()
    p = body_com[env, body_ids[b]]
    zero = wp.vec3(0.0)
    if submerged[env, b] == 0:  # out of the sand: the anchor goes
        active[env, b] = 0
        force[env, b] = zero
        torque[env, b] = zero
        return
    if active[env, b] == 0:  # just in: anchored where it is, no force yet
        active[env, b] = 1
        anchor[env, b] = p
        force[env, b] = zero
        torque[env, b] = zero
        return
    n = wp.length(p - anchor[env, b])
    d = anchor_direction(p, anchor[env, b])
    f = force[env, b]
    r = -wp.dot(f, d)
    if n <= 1.0e-7 or r <= 1.0e-6:  # nothing resists the body: the anchor follows it
        anchor[env, b] = p
        force[env, b] = zero
        torque[env, b] = zero
        return
    lam = wp.min(1.0, stiffness * n / r)
    if stiffness * n > r:  # yield
        anchor[env, b] = p - d * (r / stiffness)
    drag = -damping * body_com_vel[env, body_ids[b]]
    m = wp.length(drag)
    if m > r:  # a foot grazing the sand is not caught
        drag = drag * (r / m)
    force[env, b] = lam * f + drag
    torque[env, b] = lam * torque[env, b]
