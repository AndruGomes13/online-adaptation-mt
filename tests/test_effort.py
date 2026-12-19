"""Foot slip counts loaded feet that slide, not ones that roll or swing."""

from types import SimpleNamespace as Fake
from typing import cast

import torch
from isaaclab.envs import ManagerBasedEnv

from oamt.effort import FootSlip
from oamt.grounds.soil import Foot

RADIUS = 0.03


def test_only_loaded_sliding_feet_slip() -> None:
    # a foot that slides at 0.5 m/s, one that rolls at 2 rad/s, one that swings at 1 m/s
    velocity = torch.tensor([[[0.3, 0.4, 0.0], [2 * RADIUS, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    spin = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]])
    force = torch.tensor([[[0.0, 0.0, 100.0], [0.0, 0.0, 100.0], [0.0, 0.0, 0.0]]])
    upright = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(1, 3, 4)

    def find(names: object, preserve_order: bool = False) -> tuple[list[int], list[str]]:
        return [0, 1, 2], ["a", "b", "c"]

    robot = Fake(
        find_bodies=find,
        data=Fake(
            body_link_quat_w=Fake(torch=upright),
            body_link_lin_vel_w=Fake(torch=velocity),
            body_link_ang_vel_w=Fake(torch=spin),
        ),
    )
    sensor = Fake(find_sensors=find, data=Fake(net_normal_forces_w=Fake(torch=force)))
    env = Fake(
        cfg=Fake(foot=Foot(".*", radius=RADIUS)),
        scene={"robot": robot, "contact_forces": sensor},
        device="cpu",
    )
    slip = FootSlip(cast(ManagerBasedEnv, env))()
    torch.testing.assert_close(slip, torch.tensor([0.5]))
