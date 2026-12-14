"""The arena: the steering of its commands, its falls and exits, and its grounds."""

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from oamt.arena.env import ArenaCfg, arena_env_cfg, fell, left, steer
from oamt.arena.path_task import ArenaPathCommandCfg, paths_env_cfg
from oamt.arena.profile_task import ArenaProfileCommandCfg, profiles_env_cfg
from oamt.arena.profiles import PROFILES, Profile
from oamt.strip.layout import PITS
from oamt.strip.scene import GROUNDS


def _steer(target: tuple[float, float], direction: float) -> list[float]:
    """From the origin, heading +x, at 1 m/s."""
    args = (torch.zeros(1, 2), torch.zeros(1), torch.tensor([target]), torch.tensor([direction]))
    return steer(*args, torch.ones(1), gain=0.5, yaw_rate=(-1.0, 1.0))[0].tolist()


def test_steering_walks_along_the_direction_and_turns_it_toward_the_target() -> None:
    assert _steer((0.0, 2.0), math.pi / 2) == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    # facing away: turn in place
    assert _steer((-2.0, 0.0), 0.0) == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    vx, vy, yaw_rate = _steer((2.0, 2.0), 0.0)
    assert (vx, vy, yaw_rate) == pytest.approx((math.cos(math.pi / 4), 0.0, 0.5 * math.pi / 4))


class _Scene(dict[str, object]):
    env_origins = torch.zeros(4, 3)


def _env(ground: str, pos: list[list[float]], gravity: list[list[float]]) -> SimpleNamespace:
    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.tensor(pos)),
        projected_gravity_b=SimpleNamespace(torch=torch.tensor(gravity)),
    )
    return SimpleNamespace(
        cfg=SimpleNamespace(arena=ArenaCfg(ground=ground)),
        scene=_Scene(robot=SimpleNamespace(data=data)),
    )


def test_a_fall_is_a_tilt_or_a_low_base_and_leaving_is_past_the_edge() -> None:
    # standing, low, tilted, off the edge
    pos = [[0.0, 0, 0.5], [0.0, 0, 0.15], [0.0, 0, 0.5], [3.1, 0, 0.5]]
    up, side = [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]
    snow = _env("snow", pos, [up, up, side, up])
    assert fell(snow).tolist() == [False, True, True, False]
    assert left(snow).tolist() == [False, False, False, True]
    # water's floor is 0.2 m down: a base at 0.15 m stands in it
    assert not fell(_env("water", pos, [up] * 4))[1]


@pytest.mark.parametrize("robot", ["AnymalD", "G1"])
@pytest.mark.parametrize("ground", list(PITS))
def test_every_arena_fits_its_ground(ground: str, robot: str) -> None:
    cfg = arena_env_cfg(ground, robot)
    # the preset's backend, as building the env resolves it
    cfg.sim.physics = cfg.sim.physics.default  # ty: ignore[missing-attribute]
    GROUNDS[ground].add(cfg, cfg.arena.patch)


def test_the_g1_walks_the_paths_and_profiles_that_go_forward_only() -> None:
    paths = cast(ArenaPathCommandCfg, paths_env_cfg("ice", "G1").commands.base_velocity).paths
    assert set(paths) == {"square_left", "square_right", "circle_left", "circle_right"}
    profiles = cast(ArenaProfileCommandCfg, profiles_env_cfg("ice", "G1").commands.base_velocity)
    assert set(profiles.profiles) == set(PROFILES) - {"backward", "sideways"}


def _extent(profile: Profile, dt: float = 0.01) -> float:
    """The farthest a robot tracking `profile` exactly gets from its start [m], to about a millimetre."""
    x = y = yaw = far = 0.0
    for segment in profile.segments:
        vx, vy, wz = segment.command
        for _ in range(round(segment.duration / dt)):
            x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
            yaw += wz * dt
            far = max(far, math.hypot(x, y))
    return far


def test_every_profile_tracked_exactly_stays_inside_the_arena() -> None:
    arena = ArenaCfg()
    reach = arena.size / 2 - arena.margin
    # the circles reach it exactly, give or take the integration's error
    assert all(_extent(p) <= reach + 0.01 for p in PROFILES.values())
