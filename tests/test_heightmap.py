"""The static height map: bilinear lookups and rasterizing meshes from above."""

import math

import pytest
import torch

from oamt.terrain.heightmap import HeightMap, box_mesh, rasterize


def test_query_is_bilinear_and_reads_the_edge_off_the_map() -> None:
    hmap = HeightMap(torch.tensor([[0.0, 1.0], [2.0, 3.0]]), x0=0.0, y0=0.0, res=1.0)
    xy = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [0.25, 1.0], [5.0, -5.0]])
    assert torch.allclose(hmap.query(xy), torch.tensor([0.0, 1.0, 1.5, 2.25, 1.0]))


def test_flat_is_level_everywhere() -> None:
    hmap = HeightMap.flat("cpu", z=0.3)
    assert torch.allclose(hmap.query(torch.tensor([[0.0, 0.0], [100.0, -40.0]])), torch.tensor(0.3))


def test_rasterize_sees_the_top_of_a_turned_box_and_the_lowest_point_off_it() -> None:
    ground = box_mesh((4.0, 4.0, 0.2), (0.0, 0.0, -0.1))  # top at z = 0
    # a 1 m box turned 45 deg about z, its top at 0.5
    angle = math.pi / 4
    turned = box_mesh(
        (1.0, 1.0, 0.5), (0.0, 0.0, 0.25), (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))
    )
    hmap = rasterize([ground, turned], "cpu", res=0.05)
    z = hmap.query(torch.tensor([[0.0, 0.0], [0.65, 0.0], [0.6, 0.6], [1.5, 1.5], [3.0, 3.0]]))
    # the turned box reaches 0.707 m along x, but not to (0.6, 0.6); off the ground the map reads the lowest point
    assert z.tolist() == pytest.approx([0.5, 0.5, 0.0, 0.0, -0.2], abs=1e-4)
