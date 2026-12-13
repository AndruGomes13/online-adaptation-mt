"""The static height map: bilinear lookups and rasterizing meshes from above."""

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import isaaclab.sim as sim_utils
import pytest
import torch
from isaaclab.assets import RigidObjectCfg

from oamt.terrain.heightmap import HeightMap, box_mesh, rasterize, static_boxes

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveSceneCfg


def test_query_is_bilinear_and_reads_the_edge_off_the_map() -> None:
    hmap = HeightMap(torch.tensor([[0.0, 1.0], [2.0, 3.0]]), x0=0.0, y0=0.0, res=1.0)
    xy = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [0.25, 1.0], [5.0, -5.0]])
    assert torch.allclose(hmap.query(xy), torch.tensor([0.0, 1.0, 1.5, 2.25, 1.0]))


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


def test_static_boxes_keep_the_fixed_and_kinematic_boxes_and_skip_moving_bodies() -> None:
    def box(z: float, rigid_props: sim_utils.UsdPhysicsRigidBodyCfg | None) -> RigidObjectCfg:
        spawn = sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), rigid_props=rigid_props)
        return RigidObjectCfg(
            spawn=spawn, init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, z))
        )

    scene = SimpleNamespace(
        fixed=box(0.0, None),
        kinematic=box(
            1.0, sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True)
        ),
        moving=box(2.0, sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True)),  # a stone, say
        ball=RigidObjectCfg(spawn=sim_utils.SphereCfg(radius=0.5)),
    )
    boxes = static_boxes(cast("InteractiveSceneCfg", scene))
    assert sorted(b.centroid[2] for b in boxes) == pytest.approx([0.0, 1.0])
