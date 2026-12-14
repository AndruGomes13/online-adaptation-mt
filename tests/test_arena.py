"""The arena: the steering of its commands, its falls and exits, and its grounds."""

import math
from types import SimpleNamespace

import pytest
import torch
from isaaclab.managers import RewardTermCfg

from oamt.arena.env import ArenaCfg, arena_env_cfg, fell, left, steer
from oamt.strip.layout import PITS
from oamt.strip.scene import GROUNDS
from oamt.tasks.anymal_d.bench import BenchMixedEnvCfg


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


def _terms(group: object) -> dict[str, object]:
    return {name: term for name, term in vars(group).items() if term is not None}


def _weights(rewards: object) -> dict[str, float]:
    return {
        name: term.weight for name, term in vars(rewards).items() if isinstance(term, RewardTermCfg)
    }


def test_the_world_model_arena_records_and_rewards_what_mixed_trains_with_and_falls() -> None:
    arena, mixed = arena_env_cfg("ice", world_model=True), BenchMixedEnvCfg()
    assert _weights(arena.rewards) == {
        **_weights(mixed.rewards),
        "track_ang_vel_z_exp": 1.0,
        "dof_acc_l2": -2.5e-8,
        "termination_penalty": -2000.0,
    }
    for group in ("state", "goal", "labels"):
        assert (
            _terms(getattr(arena.observations, group)).keys()
            == _terms(getattr(mixed.observations, group)).keys()
        )
    assert arena.compute_final_obs
    with pytest.raises(ValueError, match="needs Newton"):
        arena_env_cfg("gravel", world_model=True)


def test_only_the_learning_arena_on_a_flush_ground_sends_robots_onto_the_frame() -> None:
    learning = arena_env_cfg("snow", world_model=True).arena
    assert learning.margin < 0.0 and learning.reach == learning.border
    for cfg in (arena_env_cfg("snow"), arena_env_cfg("water", world_model=True)):
        assert (cfg.arena.margin, cfg.arena.reach) == (ArenaCfg().margin, 0.0)
