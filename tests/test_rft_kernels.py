"""The Warp 3D-RFT kernels against the torch reference `oamt.sand.rft3d`, and the sand lookup of a tile grid."""

import pytest
import torch
import warp as wp

from oamt.sand import rft3d, rft_kernels
from oamt.sand.rft_kernels import SandGeometry, SandTiles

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
    # float32 trigonometry on both sides: compare against the stress scale xi
    err = (wp.to_torch(out) - expected).norm(dim=-1)
    assert float(err.max()) < 1.0e-4 * xi, f"worst case {int(err.argmax())}: {float(err.max()):.3g}"
    assert float(expected.norm(dim=-1).max()) > 0.1 * xi  # the cases do load the elements


def _tiles(depth: list[list[float]], rim: float, tile: float = 8.0) -> SandGeometry:
    """Tiles of `tile` m centred on the origin."""
    grid = torch.tensor(depth)
    rows, cols = grid.shape
    x_min, y_min = -0.5 * tile * rows, -0.5 * tile * cols
    return SandTiles(grid, x_min, y_min, (tile, tile), rim).geometry()


def test_tiles_find_sand_inside_the_rims_and_on_the_grid_only() -> None:
    # 2 x 2 tiles of 8 m over [-8, 8]^2; tile (1, 0) has no sand
    geo = _tiles([[0.1, 0.2], [0.0, 0.3]], rim=0.1)
    points = torch.tensor(
        [
            [-4.0, -4.0, 0.0],  # tile (0, 0)
            [-4.0, 4.0, 0.0],  # tile (0, 1)
            [4.0, -4.0, 0.0],  # tile (1, 0)
            [4.0, 4.0, 0.0],  # tile (1, 1)
            [-0.05, -4.0, 0.0],  # on tile (0, 0)'s rim at x = 0
            [-0.15, -4.0, 0.0],  # just inside it
            [-4.0, -7.95, 0.0],  # on the rim at the grid's edge
            [-8.5, -4.0, 0.0],  # off the grid
            [-4.0, 9.0, 0.0],
        ]
    )[None]
    _, depth = rft_kernels.query(geo, points)
    assert depth[0].tolist() == pytest.approx([0.1, 0.2, 0.0, 0.3, 0.0, 0.1, 0.0, 0.0, 0.0])
    # a flat bed per env instead: surface heights 0.15 and 1.0, depths 0.15 and none
    bed = rft_kernels.bed_geometry(torch.tensor([0.15, 1.0]), torch.tensor([0.15, 0.0]))
    surface, depth = rft_kernels.query(bed, torch.zeros(2, 1, 3))
    assert surface[:, 0].tolist() == pytest.approx([0.15, 1.0])
    assert depth[:, 0].tolist() == pytest.approx([0.15, 0.0])


def _rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate `v` by quaternions `q` (x, y, z, w)."""
    xyz, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


# The wrench tests: 3 bodies per env, of which 0 and 2 are sand bodies, scattered across the edge x = 0 between a
# pit (x < 0, rim 0.05 m) and plain ground, partly sunk.
NUM_ENVS = 64
SAND_BODIES = torch.tensor([0, 2])


def _pit() -> SandGeometry:
    return _tiles([[0.2], [0.0]], rim=0.05)


def _scene(seed: int, z0: float) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    pos = torch.rand(NUM_ENVS, 3, 3, generator=gen) * torch.tensor([0.6, 2.0, 0.12])
    pos += torch.tensor([-0.3, -3.0, z0])
    quat = torch.randn(NUM_ENVS, 3, 4, generator=gen)
    return {
        "pos": pos,
        "quat": quat / quat.norm(dim=-1, keepdim=True),
        "lin_vel": torch.randn(NUM_ENVS, 3, 3, generator=gen) * 0.5,
        "ang_vel": torch.randn(NUM_ENVS, 3, 3, generator=gen),
        "com": pos + 0.01 * torch.randn(NUM_ENVS, 3, 3, generator=gen),
        "xi": 2.0e6 + 2.0e6 * torch.rand(NUM_ENVS, generator=gen),
        "mu": 0.4 + 0.4 * torch.rand(NUM_ENVS, generator=gen),
    }


def _body_inputs(s: dict[str, torch.Tensor]) -> list[object]:
    """The kernels' xi, mu, body_pos and body_quat."""
    quat = wp.from_torch(s["quat"].contiguous(), dtype=wp.quat)
    return [wp.from_torch(s["xi"]), wp.from_torch(s["mu"]), _vec3(s["pos"]), quat]


def _reference_wrench(
    s: dict[str, torch.Tensor],
    grid: rft3d.SurfaceGrid,
    elem_body: torch.Tensor,
    lin_vel: torch.Tensor,
    ang_vel: torch.Tensor,
    v_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Force, moment about the CoM and submerged element count of each sand body moving at `lin_vel`, `ang_vel`."""
    ids = SAND_BODIES[elem_body]
    q = s["quat"][:, ids]
    r = _rotate(q, grid.points.expand(NUM_ENVS, -1, -1))
    p = s["pos"][:, ids] + r
    n = _rotate(q, grid.normals.expand(NUM_ENVS, -1, -1))
    vel = lin_vel[:, elem_body] + torch.linalg.cross(ang_vel[:, elem_body], r, dim=-1)
    in_pit = (p[..., 0] < -0.05) & (p[..., 0] > -8.0 + 0.05)
    depth = (-p[..., 2]).clamp(min=0.0) * in_pit
    alpha = rft3d.rft_alpha(n, vel, s["xi"][:, None], s["mu"][:, None], v_eps, True)
    d_force = alpha * (depth * grid.areas)[..., None]
    lever = p - s["com"][:, ids]
    shape = (NUM_ENVS, len(SAND_BODIES))
    force = torch.zeros(*shape, 3).index_add_(1, elem_body, d_force)
    torque = torch.zeros(*shape, 3).index_add_(
        1, elem_body, torch.linalg.cross(lever, d_force, dim=-1)
    )
    count = torch.zeros(shape).index_add_(1, elem_body, (depth > 0).float())
    return force, torque, count


def _element_inputs(grid: rft3d.SurfaceGrid, elem_body: torch.Tensor) -> list[object]:
    """The kernels' elem_body, body_ids, points, normals and areas."""
    return [
        wp.from_torch(elem_body.int()),
        wp.from_torch(SAND_BODIES.int()),
        _vec3(grid.points),
        _vec3(grid.normals),
        wp.from_torch(grid.areas.contiguous()),
    ]


def test_wrench_matches_torch_reference_across_a_tile_edge() -> None:
    """The elements on the pit's side of its rim alone carry the load."""
    s = _scene(seed=1, z0=-0.08)
    box = rft3d.box_surface_grid((-0.1, -0.04, -0.03), (0.1, 0.04, 0.03), per_face=5)
    sphere = rft3d.sphere_surface_grid(0.03, 64)
    grid = rft3d.SurfaceGrid(
        torch.cat((box.points, sphere.points)),
        torch.cat((box.normals, sphere.normals)),
        torch.cat((box.areas, sphere.areas)),
    )
    elem_body = torch.cat((torch.zeros(len(box.areas)), torch.ones(len(sphere.areas)))).long()

    force = wp.zeros((NUM_ENVS, 2), dtype=wp.vec3, device=DEVICE)
    torque = wp.zeros((NUM_ENVS, 2), dtype=wp.vec3, device=DEVICE)
    xi, mu, pos, quat = _body_inputs(s)
    wp.launch(
        rft_kernels.rft_wrench,
        dim=(NUM_ENVS, len(grid.areas)),
        inputs=[
            _pit(),
            xi,
            mu,
            0.01,
            1,
            pos,
            quat,
            *(_vec3(s[k]) for k in ("lin_vel", "ang_vel", "com")),
            *_element_inputs(grid, elem_body),
        ],
        outputs=[force, torque],
        device=DEVICE,
    )

    lin_vel, ang_vel = s["lin_vel"][:, SAND_BODIES], s["ang_vel"][:, SAND_BODIES]
    expected_f, expected_t, _ = _reference_wrench(s, grid, elem_body, lin_vel, ang_vel, 0.01)
    scale = float(expected_f.norm(dim=-1).max())
    assert scale > 10.0  # some bodies are sunk in the pit
    torch.testing.assert_close(wp.to_torch(force), expected_f, atol=1.0e-4 * scale, rtol=1.0e-4)
    torch.testing.assert_close(wp.to_torch(torque), expected_t, atol=1.0e-5 * scale, rtol=1.0e-4)
    beyond = s["pos"][:, SAND_BODIES, 0] > 0.2
    assert beyond.any() and float(wp.to_torch(force)[beyond].abs().max()) == 0.0


def test_elastoplastic_kernels_match_torch_reference() -> None:
    """Bodies out of the sand, just in, holding below yield and yielding, by the pit's edge."""
    s = _scene(seed=2, z0=-0.06)
    box = rft3d.box_surface_grid((-0.1, -0.04, -0.03), (0.1, 0.04, 0.03), per_face=5)
    grid = rft3d.SurfaceGrid(box.points.repeat(2, 1), box.normals.repeat(2, 1), box.areas.repeat(2))
    elem_body = torch.arange(2).repeat_interleave(len(box.areas))
    gen = torch.Generator().manual_seed(3)
    com, vel = s["com"][:, SAND_BODIES], s["lin_vel"][:, SAND_BODIES]
    # anchors millimetres to centimetres off, some bodies without one
    anchor = com + 0.02 * torch.randn(len(com), 2, 3, generator=gen)
    anchored = (torch.rand(len(com), 2, generator=gen) < 0.8).int()
    stiffness, damping = 1.0e4, 40.0

    # the torch reference
    u = com - anchor
    n = u.norm(dim=-1, keepdim=True)
    down = torch.tensor([0.0, 0.0, -1.0]).expand_as(u)
    d = torch.where(n > 1.0e-7, u / n, down)
    f, t, submerged = _reference_wrench(s, grid, elem_body, d, torch.zeros_like(d), 0.0)
    r = -(f * d).sum(-1, keepdim=True)
    lam = (stiffness * n / r.clamp(min=1.0e-12)).clamp(max=1.0)
    anchor_ref = torch.where(stiffness * n > r, com - d * r / stiffness, anchor)
    free = (n <= 1.0e-7) | (r <= 1.0e-6)
    new = ((anchored == 0) & (submerged > 0))[..., None]
    zero = free | new | (submerged == 0)[..., None]
    drag = -damping * vel
    drag = drag * (r / drag.norm(dim=-1, keepdim=True).clamp(min=1.0e-12)).clamp(max=1.0)
    f_ref = torch.where(zero, 0.0, lam * f + drag)
    t_ref = torch.where(zero, 0.0, lam * t)
    anchor_ref = torch.where(free | new, com, anchor_ref)
    anchored_ref = (submerged > 0).int()

    xi, mu, pos, quat = _body_inputs(s)
    elements = _element_inputs(grid, elem_body)
    wp_anchor, wp_anchored = _vec3(anchor.clone()), wp.from_torch(anchored.clone())
    force = wp.zeros((NUM_ENVS, 2), dtype=wp.vec3, device=DEVICE)
    torque = wp.zeros((NUM_ENVS, 2), dtype=wp.vec3, device=DEVICE)
    wp_submerged = wp.zeros((NUM_ENVS, 2), dtype=wp.int32, device=DEVICE)
    wp.launch(
        rft_kernels.rft_yield,
        dim=(NUM_ENVS, len(grid.areas)),
        inputs=[_pit(), xi, mu, pos, quat, _vec3(s["com"]), *elements, wp_anchor],
        outputs=[force, torque, wp_submerged],
        device=DEVICE,
    )
    wp.launch(
        rft_kernels.elastoplastic_update,
        dim=(NUM_ENVS, 2),
        inputs=[
            _vec3(s["com"]),
            _vec3(s["lin_vel"]),
            elements[1],
            stiffness,
            damping,
            wp_submerged,
        ],
        outputs=[wp_anchor, wp_anchored, force, torque],
        device=DEVICE,
    )

    scale = float(f.norm(dim=-1).max())
    assert scale > 10.0
    kept = (anchored == 1) & (anchored_ref == 1)
    moved = (anchor_ref - anchor).norm(dim=-1) > 1.0e-6
    states = {
        "out": (anchored_ref == 0).any(),
        "new": ((anchored == 0) & (anchored_ref == 1)).any(),
        "hold": (kept & ~moved).any(),
        "yield": (kept & moved).any(),
    }
    assert all(bool(v) for v in states.values()), states
    torch.testing.assert_close(wp.to_torch(force), f_ref, atol=1.0e-4 * scale, rtol=1.0e-4)
    torch.testing.assert_close(wp.to_torch(torque), t_ref, atol=1.0e-5 * scale, rtol=1.0e-4)
    # the anchor of a body out of the sand is never read
    held = anchored_ref == 1
    torch.testing.assert_close(
        wp.to_torch(wp_anchor)[held], anchor_ref[held], atol=1.0e-6, rtol=1.0e-5
    )
    assert torch.equal(wp.to_torch(wp_anchored), anchored_ref)
