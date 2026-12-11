"""The arena: its frame, the steering of its commands, its falls and exits."""

import math
from types import SimpleNamespace

import pytest
import torch

from oamt.arena.env import ArenaCfg, ArenaEnvCfg, fell, left, steer
from oamt.strip.layout import PITS
from oamt.strip.scene import GROUNDS


def _corners(box):  # noqa: ANN001, ANN202
    lower = tuple(c - s / 2 for c, s in zip(box.center, box.size, strict=True))
    upper = tuple(c + s / 2 for c, s in zip(box.center, box.size, strict=True))
    return lower, upper


def test_the_frame_surrounds_the_ground_flush_with_its_surface() -> None:
    arena = ArenaCfg(ground="water", size=6.0, border=1.0)
    boxes = {box.name: _corners(box) for box in arena.boxes()}
    (x0, y0, z0), (x1, y1, z1) = arena.patch.bounds
    assert (x0, y0, x1, y1, z1) == (-3.0, -3.0, 3.0, 3.0, 0.0)
    assert z0 == pytest.approx(-PITS["water"][0])
    assert boxes["floor"][0][:2] == pytest.approx((-3.0, -3.0))
    assert boxes["floor"][1] == pytest.approx((3.0, 3.0, z0))
    area = 0.0
    for name, (lower, upper) in boxes.items():
        if name.startswith("frame"):
            assert upper[2] == 0.0
            area += (upper[0] - lower[0]) * (upper[1] - lower[1])
    assert area == pytest.approx(8.0**2 - 6.0**2)


def _steer(heading: float, target: tuple[float, float], direction: float) -> list[float]:
    command = steer(
        torch.zeros(1, 2),
        torch.tensor([heading]),
        torch.tensor([target]),
        torch.tensor([direction]),
        torch.tensor([1.0]),
        gain=0.5,
        yaw_rate=(-1.0, 1.0),
    )
    return command[0].tolist()


def test_steering_walks_along_the_direction_and_turns_it_toward_the_target() -> None:
    assert _steer(0.0, (2.0, 0.0), 0.0) == pytest.approx([1.0, 0.0, 0.0])
    # sideways to a target on the left
    assert _steer(0.0, (0.0, 2.0), math.pi / 2) == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    # facing away: turn in place
    assert _steer(0.0, (-2.0, 0.0), 0.0) == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    vx, vy, yaw_rate = _steer(0.0, (2.0, 2.0), 0.0)
    assert vx == pytest.approx(math.cos(math.pi / 4)) and vy == 0.0
    assert yaw_rate == pytest.approx(0.5 * math.pi / 4)


class _Scene(dict[str, object]):
    env_origins = torch.zeros(5, 3)


def _env(ground: str, pos: list[list[float]], tilted: int | None = None) -> SimpleNamespace:
    gravity = torch.tensor([[0.0, 0.0, -1.0]] * len(pos))
    if tilted is not None:
        gravity[tilted] = torch.tensor([0.0, -1.0, 0.0])
    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.tensor(pos)),
        projected_gravity_b=SimpleNamespace(torch=gravity),
    )
    return SimpleNamespace(
        cfg=SimpleNamespace(arena=ArenaCfg(ground=ground)),
        scene=_Scene(robot=SimpleNamespace(data=data)),
    )


def test_a_fall_is_a_tilt_or_a_low_base_and_leaving_is_past_the_edge() -> None:
    # standing, low, tilted, off the edge, at a corner inside
    pos = [[0.0, 0, 0.5], [0.0, 0, 0.15], [0.0, 0, 0.5], [3.1, 0, 0.5], [-2.9, 2.9, 0.5]]
    snow = _env("snow", pos, tilted=2)
    assert fell(snow).tolist() == [False, True, True, False, False]
    assert left(snow).tolist() == [False, False, False, True, False]
    # water's floor is 0.2 m down: a base at 0.15 m stands in it
    assert fell(_env("water", pos)).tolist() == [False] * 5


@pytest.mark.parametrize("ground", list(PITS))
def test_every_arena_fits_its_ground(ground: str) -> None:
    cfg = ArenaEnvCfg()
    presets = cfg.sim.physics
    cfg.sim.physics = presets.ovphysx if ground == "gravel" else presets.newton_mjwarp  # ty: ignore[missing-attribute]
    GROUNDS[ground].add(cfg, ArenaCfg(ground=ground).patch)
