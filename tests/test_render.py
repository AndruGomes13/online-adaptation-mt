"""`oamt-render`: the soil surface as a mesh."""

import torch

from oamt.cli.render import grid_mesh


def test_grid_mesh_normals_follow_the_slope() -> None:
    flat = torch.zeros(3, 4)
    points, normals, triangles = grid_mesh(flat, 1.0, -1.0, 0.5, 1.0)
    assert points.shape == (12, 3) and triangles.shape == (2 * 3 * 2, 3)
    assert torch.equal(points[5], torch.tensor([1.5, 0.0, 0.0]))  # row 1 (y), column 1 (x)
    assert torch.allclose(normals, torch.tensor([0.0, 0.0, 1.0]).expand(12, 3))
    ramp = torch.arange(4.0).expand(3, 4) * 0.5  # rises 1 m per m along x
    _, normals, _ = grid_mesh(ramp, 0.0, 0.0, 0.5, 1.0)
    assert torch.allclose(normals, torch.tensor([-1.0, 0.0, 1.0]).expand(12, 3) / 2**0.5)
