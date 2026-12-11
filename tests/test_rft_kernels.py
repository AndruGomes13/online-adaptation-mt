"""The Warp 3D-RFT kernels against the torch reference `oamt.sand.rft3d`, and the sand lookup of a tile grid."""

import math
from collections.abc import Callable
from functools import partial

import pytest
import torch
import warp as wp

from oamt.sand import rft3d, rft_kernels
from oamt.sand.rft_kernels import SandGeometry

DEVICE = "cpu"


@wp.kernel
def _stress(
    normals: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    xi: float,
    mu: float,
    v_eps: float,
    plastic: int,
    out: wp.array[wp.vec3],
) -> None:
    i = wp.tid()
    out[i] = rft_kernels.rft_stress(normals[i], vel[i], xi, mu, v_eps, plastic)


def _vec3(t: torch.Tensor) -> wp.array[wp.vec3]:
    return wp.from_torch(t.contiguous(), dtype=wp.vec3)


def _cases(n: int = 4000) -> tuple[torch.Tensor, torch.Tensor]:
    """Random normals and velocities, plus the axis-aligned normals of a box's faces at rest and moving."""
    gen = torch.Generator().manual_seed(0)
    normals = torch.randn(n, 3, generator=gen)
    vel = torch.randn(n, 3, generator=gen) * torch.rand(n, 1, generator=gen)
    axes = torch.cat((torch.eye(3), -torch.eye(3)))
    moves = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, -0.3], [0.0, 0.0, 0.2], [0.5, 0.0, 0.0], [0.3, -0.2, -0.1]]
    )
    box_n = axes.repeat_interleave(len(moves), 0)
    box_v = moves.repeat(len(axes), 1)
    normals = torch.cat((normals / normals.norm(dim=-1, keepdim=True), box_n))
    return normals, torch.cat((vel, box_v))


@pytest.mark.parametrize("plastic", [True, False])
def test_stress_matches_torch_reference(plastic: bool) -> None:
    normals, vel = _cases()
    xi, mu, v_eps = 3.5e6, 0.8, 0.01
    out = wp.zeros(len(normals), dtype=wp.vec3, device=DEVICE)
    wp.launch(
        _stress,
        dim=len(normals),
        inputs=[_vec3(normals), _vec3(vel), xi, mu, v_eps, int(plastic)],
        outputs=[out],
        device=DEVICE,
    )
    expected = rft3d.rft_alpha(normals, vel, xi, mu, v_eps, plastic)
    got = wp.to_torch(out)
    # float32 trigonometry on both sides: compare against the stress scale xi
    err = (got - expected).norm(dim=-1)
    assert float(err.max()) < 1.0e-4 * xi, f"worst case {int(err.argmax())}: {float(err.max()):.3g}"
    assert float(expected.norm(dim=-1).max()) > 0.1 * xi  # the cases do load the elements


def _tiles(
    depth: list[list[float]], tile: float = 8.0, rim: float = 0.1, surface: float = 0.0
) -> SandGeometry:
    grid = torch.tensor(depth)
    geo = SandGeometry()
    geo.tiled = 1
    geo.env_surface_z = wp.zeros(1, dtype=float, device=DEVICE)
    geo.env_depth = wp.zeros(1, dtype=float, device=DEVICE)
    geo.tile_depth = wp.from_torch(grid)
    geo.tile_surface_z = wp.from_torch(torch.full_like(grid, surface))
    geo.x_min, geo.y_min = -0.5 * tile * grid.shape[0], -0.5 * tile * grid.shape[1]
    geo.tile_x = geo.tile_y = tile
    geo.rim = rim
    return geo


def _under(geo: SandGeometry, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, m = points.shape[:2]
    surface = wp.zeros((n, m), dtype=float, device=DEVICE)
    depth = wp.zeros((n, m), dtype=float, device=DEVICE)
    wp.launch(
        rft_kernels.sand_under,
        dim=(n, m),
        inputs=[geo, wp.from_torch(points.contiguous(), dtype=wp.vec3)],
        outputs=[surface, depth],
        device=DEVICE,
    )
    return wp.to_torch(surface), wp.to_torch(depth)


def test_tiles_find_sand_inside_the_rims_and_on_the_grid_only() -> None:
    # 2 x 2 tiles of 8 m over [-8, 8]^2; row 0 (x < 0) sand, row 1 none but tile (1, 1)
    geo = _tiles([[0.1, 0.2], [0.0, 0.3]])
    points = torch.tensor(
        [
            [-4.0, -4.0, 0.0],  # tile (0, 0)
            [-4.0, 4.0, 0.0],  # tile (0, 1)
            [4.0, -4.0, 0.0],  # tile (1, 0): no sand
            [4.0, 4.0, 0.0],  # tile (1, 1)
            [-0.05, -4.0, 0.0],  # on tile (0, 0)'s rim at x = 0
            [-0.15, -4.0, 0.0],  # just inside it
            [-4.0, -7.95, 0.0],  # on the rim at the grid's edge
            [-8.5, -4.0, 0.0],  # off the grid: the terrain's border
            [-4.0, 9.0, 0.0],
        ]
    )[None]
    surface, depth = _under(geo, points)
    assert depth[0].tolist() == pytest.approx([0.1, 0.2, 0.0, 0.3, 0.0, 0.1, 0.0, 0.0, 0.0])
    assert surface[0].tolist() == pytest.approx([0.0] * 9)


def test_flat_bed_is_per_env() -> None:
    geo = _tiles([[0.0]])
    geo.tiled = 0
    geo.env_surface_z = wp.from_torch(torch.tensor([0.15, 1.0]))
    geo.env_depth = wp.from_torch(torch.tensor([0.15, 0.0]))
    surface, depth = _under(geo, torch.zeros(2, 1, 3))
    assert surface[:, 0].tolist() == pytest.approx([0.15, 1.0])
    assert depth[:, 0].tolist() == pytest.approx([0.15, 0.0])


def _rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate `v` by quaternions `q` (x, y, z, w)."""
    xyz, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def test_wrench_matches_torch_reference_across_a_tile_edge() -> None:
    """Feet half in a pit, half on its rim and beyond: the elements on the sand side alone carry the load."""
    gen = torch.Generator().manual_seed(1)
    num_envs, num_bodies = 64, 3  # body 1 is not a sand body
    sand_bodies = [0, 2]
    grid = rft3d.box_surface_grid((-0.1, -0.04, -0.03), (0.1, 0.04, 0.03), per_face=5)
    sphere = rft3d.sphere_surface_grid(0.03, 64)
    points = torch.cat((grid.points, sphere.points))
    normals = torch.cat((grid.normals, sphere.normals))
    areas = torch.cat((grid.areas, sphere.areas))
    elem_body = torch.cat((torch.zeros(len(grid.areas)), torch.ones(len(sphere.areas)))).long()
    # bodies scattered around the edge x = 0 between a pit (x < 0) and plain ground, partly sunk
    pos = torch.rand(num_envs, num_bodies, 3, generator=gen) * torch.tensor([0.6, 2.0, 0.12])
    pos += torch.tensor([-0.3, -3.0, -0.08])
    quat = torch.randn(num_envs, num_bodies, 4, generator=gen)
    quat /= quat.norm(dim=-1, keepdim=True)
    lin_vel = torch.randn(num_envs, num_bodies, 3, generator=gen) * 0.5
    ang_vel = torch.randn(num_envs, num_bodies, 3, generator=gen)
    com = pos + 0.01 * torch.randn(num_envs, num_bodies, 3, generator=gen)
    xi = 2.0e6 + 2.0e6 * torch.rand(num_envs, generator=gen)
    mu = 0.4 + 0.4 * torch.rand(num_envs, generator=gen)
    geo = _tiles([[0.2], [0.0]], rim=0.05)

    force = wp.zeros((num_envs, len(sand_bodies)), dtype=wp.vec3, device=DEVICE)
    torque = wp.zeros((num_envs, len(sand_bodies)), dtype=wp.vec3, device=DEVICE)
    wp.launch(
        rft_kernels.rft_wrench,
        dim=(num_envs, len(areas)),
        inputs=[
            geo,
            wp.from_torch(xi),
            wp.from_torch(mu),
            0.01,
            1,
            *(_vec3(t) for t in (pos,)),
            wp.from_torch(quat.contiguous(), dtype=wp.quat),
            *(_vec3(t) for t in (lin_vel, ang_vel, com)),
            wp.from_torch(elem_body.int()),
            wp.from_torch(torch.tensor(sand_bodies, dtype=torch.int32)),
            _vec3(points),
            _vec3(normals),
            wp.from_torch(areas),
        ],
        outputs=[force, torque],
        device=DEVICE,
    )

    # the torch reference: the old per-env computation, with the pit as a mask
    ids = torch.tensor(sand_bodies)[elem_body]
    q = quat[:, ids]
    r = _rotate(q, points.expand(num_envs, -1, -1))
    pts = pos[:, ids] + r
    n = _rotate(q, normals.expand(num_envs, -1, -1))
    vel = lin_vel[:, ids] + torch.linalg.cross(ang_vel[:, ids], r, dim=-1)
    in_pit = (pts[..., 0] < -0.05) & (pts[..., 0] > -8.0 + 0.05)
    depth = (-pts[..., 2]).clamp(min=0.0) * in_pit
    alpha = rft3d.rft_alpha(n, vel, xi[:, None], mu[:, None], 0.01, True)
    d_force = alpha * (depth * areas)[..., None]
    expected_f = torch.zeros(num_envs, 2, 3).index_add_(1, elem_body, d_force)
    lever = pts - com[:, ids]
    expected_t = torch.zeros(num_envs, 2, 3).index_add_(
        1, elem_body, torch.linalg.cross(lever, d_force, dim=-1)
    )

    scale = float(expected_f.norm(dim=-1).max())
    assert scale > 10.0  # some bodies are sunk in the pit
    torch.testing.assert_close(wp.to_torch(force), expected_f, atol=1.0e-4 * scale, rtol=1.0e-4)
    torch.testing.assert_close(wp.to_torch(torque), expected_t, atol=1.0e-5 * scale, rtol=1.0e-4)
    # the bodies beyond the edge feel nothing
    beyond = pos[:, sand_bodies, 0] > 0.2
    assert float(wp.to_torch(force)[beyond].abs().max()) == 0.0
    assert math.isfinite(scale)


def _elastoplastic_reference(
    rft: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    com: torch.Tensor,
    vel: torch.Tensor,
    anchor: torch.Tensor,
    anchored: torch.Tensor,
    stiffness: float,
    damping: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The elastoplastic step in torch: (force, torque, anchor, anchored) after one physics step.

    `rft(direction)` gives the 3D-RFT force, moment and submerged element count of each body moving along
    `direction` (all [..., 3] or [...]).
    """
    u = com - anchor
    n = u.norm(dim=-1, keepdim=True)
    down = torch.tensor([0.0, 0.0, -1.0]).expand_as(u)
    d = torch.where((anchored[..., None] != 0) & (n > 1.0e-7), u / n.clamp(min=1.0e-12), down)
    f, t, submerged = rft(d)
    r = -(f * d).sum(-1, keepdim=True)
    lam = (stiffness * n / r.clamp(min=1.0e-12)).clamp(max=1.0)
    force = lam * f - damping * vel
    torque = lam * t
    new_anchor = torch.where(stiffness * n > r, com - d * r / stiffness, anchor)
    free = (n <= 1.0e-7) | (r <= 1.0e-6)
    new_anchor = torch.where(free, com, new_anchor)
    force, torque = torch.where(free, 0.0, force), torch.where(free, 0.0, torque)
    out, new = (submerged == 0)[..., None], (anchored == 0)[..., None] & (submerged > 0)[..., None]
    force = torch.where(out | new, 0.0, force)
    torque = torch.where(out | new, 0.0, torque)
    new_anchor = torch.where(new, com, new_anchor)
    new_anchored = (submerged > 0).int()
    return force, torque, new_anchor, new_anchored


def test_elastoplastic_kernels_match_torch_reference() -> None:
    """Bodies out of the sand, just in, holding below yield and yielding, by the pit's edge."""
    gen = torch.Generator().manual_seed(2)
    num_envs, num_bodies = 64, 3
    grid = rft3d.box_surface_grid((-0.1, -0.04, -0.03), (0.1, 0.04, 0.03), per_face=5)
    pts, nrm, area = grid.points, grid.normals, grid.areas
    points, normals, areas = pts.repeat(2, 1), nrm.repeat(2, 1), area.repeat(2)
    elem_body = torch.arange(2).repeat_interleave(len(area))
    sand_bodies = [0, 2]
    pos = torch.rand(num_envs, num_bodies, 3, generator=gen) * torch.tensor([0.6, 2.0, 0.12])
    pos += torch.tensor([-0.3, -3.0, -0.06])
    quat = torch.randn(num_envs, num_bodies, 4, generator=gen)
    quat /= quat.norm(dim=-1, keepdim=True)
    com = pos + 0.01 * torch.randn(num_envs, num_bodies, 3, generator=gen)
    vel = torch.randn(num_envs, num_bodies, 3, generator=gen)
    xi = 2.0e6 + 2.0e6 * torch.rand(num_envs, generator=gen)
    mu = 0.4 + 0.4 * torch.rand(num_envs, generator=gen)
    geo = _tiles([[0.2], [0.0]], rim=0.05)
    ids = torch.tensor(sand_bodies)
    # anchors a few millimetres to centimetres off, some bodies without one
    anchor = com[:, ids] + 0.02 * torch.randn(num_envs, 2, 3, generator=gen)
    anchored = (torch.rand(num_envs, 2, generator=gen) < 0.8).int()
    stiffness, damping = 1.0e4, 40.0

    def rft(direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = quat[:, ids][:, elem_body]
        p = pos[:, ids][:, elem_body] + _rotate(q, points.expand(num_envs, -1, -1))
        n = _rotate(q, normals.expand(num_envs, -1, -1))
        in_pit = (p[..., 0] < -0.05) & (p[..., 0] > -8.0 + 0.05)
        depth = (-p[..., 2]).clamp(min=0.0) * in_pit
        alpha = rft3d.rft_alpha(n, direction[:, elem_body], xi[:, None], mu[:, None], 0.0, True)
        d_force = alpha * (depth * areas)[..., None]
        f = torch.zeros(num_envs, 2, 3).index_add_(1, elem_body, d_force)
        lever = p - com[:, ids][:, elem_body]
        t = torch.zeros(num_envs, 2, 3).index_add_(
            1, elem_body, torch.linalg.cross(lever, d_force, dim=-1)
        )
        count = torch.zeros(num_envs, 2).index_add_(1, elem_body, (depth > 0).float())
        return f, t, count

    expected = _elastoplastic_reference(
        rft, com[:, ids], vel[:, ids], anchor, anchored, stiffness, damping
    )

    v3 = _vec3
    body_ids = wp.from_torch(ids.int())
    wp_anchor, wp_anchored = v3(anchor.clone()), wp.from_torch(anchored.clone())
    direction = wp.zeros((num_envs, 2), dtype=wp.vec3, device=DEVICE)
    force = wp.zeros((num_envs, 2), dtype=wp.vec3, device=DEVICE)
    torque = wp.zeros((num_envs, 2), dtype=wp.vec3, device=DEVICE)
    submerged = wp.zeros((num_envs, 2), dtype=wp.int32, device=DEVICE)
    wp.launch(
        rft_kernels.anchor_direction,
        dim=(num_envs, 2),
        inputs=[v3(com), body_ids, wp_anchor, wp_anchored],
        outputs=[direction],
        device=DEVICE,
    )
    wp.launch(
        rft_kernels.rft_yield,
        dim=(num_envs, len(areas)),
        inputs=[
            geo,
            wp.from_torch(xi),
            wp.from_torch(mu),
            v3(pos),
            wp.from_torch(quat.contiguous(), dtype=wp.quat),
            v3(com),
            wp.from_torch(elem_body.int()),
            body_ids,
            v3(points),
            v3(normals),
            wp.from_torch(areas),
            direction,
        ],
        outputs=[force, torque, submerged],
        device=DEVICE,
    )
    wp.launch(
        rft_kernels.elastoplastic_update,
        dim=(num_envs, 2),
        inputs=[v3(com), v3(vel), body_ids, stiffness, damping, submerged],
        outputs=[wp_anchor, wp_anchored, force, torque],
        device=DEVICE,
    )
    f_ref, t_ref, anchor_ref, anchored_ref = expected
    scale = float(f_ref.norm(dim=-1).max())
    assert scale > 10.0
    # the cases all occur
    states = {
        "out": (anchored_ref == 0).any(),
        "new": ((anchored == 0) & (anchored_ref == 1)).any(),
        "yield": ((anchor_ref - anchor).norm(dim=-1) > 1.0e-6).logical_and(anchored == 1).any(),
    }
    assert all(bool(v) for v in states.values()), states
    torch.testing.assert_close(wp.to_torch(force), f_ref, atol=1.0e-4 * scale, rtol=1.0e-4)
    torch.testing.assert_close(wp.to_torch(torque), t_ref, atol=1.0e-5 * scale, rtol=1.0e-4)
    # a body out of the sand has no anchor: whatever is left there is never read
    held = anchored_ref == 1
    torch.testing.assert_close(
        wp.to_torch(wp_anchor)[held], anchor_ref[held], atol=1.0e-6, rtol=1.0e-5
    )
    assert torch.equal(wp.to_torch(wp_anchored), anchored_ref)


def test_elastoplastic_sand_holds_a_light_loaded_foot_still() -> None:
    """A 0.3 kg sphere foot under a 12 kg leg load, sand explicit per 5 ms: pure 3D-RFT chatters, this does not.

    The leg is a spring and damper to the body, integrated finely within each step (PhysX's joints are implicit).
    """
    sphere = rft3d.sphere_surface_grid(0.03, 64)
    xi, mu = float(rft3d.xi_coefficient(3310.0, 0.6)), 0.8

    def rft(c: torch.Tensor, direction: torch.Tensor) -> tuple[torch.Tensor, bool]:
        depth = (-(sphere.points[:, 2] + c[2])).clamp(min=0.0)
        vel = direction.expand_as(sphere.points)
        alpha = rft3d.rft_alpha(sphere.normals, vel, xi, mu, 0.0)
        return (alpha * (depth * sphere.areas)[:, None]).sum(0), bool((depth > 0).any())

    def yield_wrench(
        c: torch.Tensor, direction: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        force, submerged = rft(c, direction)
        return force, torch.zeros(3), torch.tensor(float(submerged))

    def peak_speed(elastoplastic: bool) -> tuple[float, float]:
        m, big_m, k_leg, c_leg, dt, sub = 0.3, 12.0, 4000.0, 150.0, 0.005, 20
        g = torch.tensor([0.0, 0.0, -9.81])
        cf, vf = torch.tensor([0.0, 0.0, 0.03]), torch.zeros(3)
        cb, vb = cf + torch.tensor([0.0, 0.0, 0.4 - big_m * 9.81 / k_leg]), torch.zeros(3)
        anchor, anchored, speeds, lift = cf.clone(), torch.tensor(0), [], []
        for step in range(300):
            if elastoplastic:
                force, torque, a, s = _elastoplastic_reference(
                    partial(yield_wrench, cf), cf, vf, anchor, anchored, 1.0e4, 40.0
                )
                anchor, anchored = a, s
                assert float(torque.abs().max()) == 0.0
            else:
                force, _ = rft(cf, vf - torch.tensor([0.0, 0.0, 0.01]))
            h = dt / sub
            for _ in range(sub):
                leg = k_leg * (cb - cf - torch.tensor([0.0, 0.0, 0.4])) + c_leg * (vb - vf)
                vf = vf + h * (force + leg + m * g) / m
                vb = vb + h * (-leg + big_m * g) / big_m
                cf, cb = cf + h * vf, cb + h * vb
            if step >= 100:
                speeds.append(float(vf.norm()))
                lift.append(float(force[2]))
        return max(speeds), sum(lift) / len(lift) / ((m + big_m) * 9.81)

    pure, _ = peak_speed(False)
    held, carried = peak_speed(True)
    assert pure > 0.3, pure  # the chatter this model removes
    assert held < 0.05, held
    assert carried == pytest.approx(1.0, abs=0.05)
