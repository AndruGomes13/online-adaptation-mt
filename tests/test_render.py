"""`oamt-render`: the soil surface as a mesh."""

import torch

from oamt.cli.render import cubes, grid_mesh, top_surface


def test_grid_mesh_normals_follow_the_slope() -> None:
    flat = torch.zeros(3, 4)
    points, normals, triangles = grid_mesh(flat, 1.0, -1.0, 0.5, 1.0)
    assert points.shape == (12, 3) and triangles.shape == (2 * 3 * 2, 3)
    assert torch.equal(points[5], torch.tensor([1.5, 0.0, 0.0]))  # row 1 (y), column 1 (x)
    assert torch.allclose(normals, torch.tensor([0.0, 0.0, 1.0]).expand(12, 3))
    ramp = torch.arange(4.0).expand(3, 4) * 0.5  # rises 1 m per m along x
    _, normals, _ = grid_mesh(ramp, 0.0, 0.0, 0.5, 1.0)
    assert torch.allclose(normals, torch.tensor([-1.0, 0.0, 1.0]).expand(12, 3) / 2**0.5)


def test_cubes_are_centred_on_their_points() -> None:
    centers = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    points, triangles = cubes(centers, 0.1)
    assert points.shape == (16, 3) and triangles.shape == (24, 3)
    assert torch.allclose(points.view(2, 8, 3).mean(dim=1), centers)
    assert torch.allclose(points[8:].amax(dim=0) - points[8:].amin(dim=0), torch.full((3,), 0.1))
    assert int(triangles[12:].min()) == 8  # the second cube indexes its own vertices


def test_top_surface_is_the_highest_grain_of_each_cell_and_low_where_there_is_none() -> None:
    grains = torch.tensor(
        [[x + 0.5, y + 0.5, z] for x in range(6) for y in range(5) for z in (-0.1, 0.0)]
    )
    outside = torch.tensor([[-0.5, 0.5, 9.0], [6.5, 0.5, 9.0]])
    surface = top_surface(torch.cat([grains, outside]), 6, 5, empty=-1.0)
    assert surface.shape == (5, 6) and torch.allclose(surface, torch.zeros(5, 6))
    dug = top_surface(grains[grains[:, 0] < 3.0], 6, 5, empty=-1.0)
    assert torch.allclose(dug[:, 0], torch.zeros(5)) and torch.allclose(dug[:, -1], -torch.ones(5))
