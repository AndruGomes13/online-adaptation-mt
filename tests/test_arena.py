"""The arena: the steering of its commands, its falls and exits, and its grounds."""

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import class_to_dict

from oamt.arena.env import ArenaCfg, arena_env_cfg, arena_train_env_cfg, ended, fell, left, steer
from oamt.arena.path_task import ArenaPathCommandCfg, paths_env_cfg
from oamt.arena.paths import PATHS
from oamt.arena.profile_task import ArenaProfileCommandCfg, profiles_env_cfg
from oamt.arena.profiles import PROFILES, exact_track
from oamt.strip.layout import PITS
from oamt.strip.scene import GROUNDS
from oamt.tasks import mdp as oamt_mdp
from oamt.tasks.anymal_d.bench import BenchRoughEnvCfg


def _steer(target: tuple[float, float], direction: float, straight: bool = False) -> list[float]:
    """From the origin, heading +x, at 1 m/s."""
    args = (torch.zeros(1, 2), torch.zeros(1), torch.tensor([target]), torch.tensor([direction]))
    return steer(*args, torch.ones(1), 0.5, (-1.0, 1.0), straight)[0].tolist()


def test_steering_walks_along_the_direction_and_turns_it_toward_the_target() -> None:
    assert _steer((0.0, 2.0), math.pi / 2) == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    # facing away: turn in place
    assert _steer((-2.0, 0.0), 0.0) == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    vx, vy, yaw_rate = _steer((2.0, 2.0), 0.0)
    assert (vx, vy, yaw_rate) == pytest.approx((math.cos(math.pi / 4), 0.0, 0.5 * math.pi / 4))


def test_learning_never_commands_a_robot_to_stand_while_it_faces_away() -> None:
    assert _steer((-2.0, 0.0), 0.0, straight=True) == pytest.approx([-1.0, 0.0, 1.0], abs=1e-6)
    assert _steer((0.0, 2.0), 0.0, straight=True) == pytest.approx(
        [0.0, 1.0, 0.25 * math.pi], abs=1e-6
    )
    assert arena_env_cfg("ice", world_model=True).arena.straight
    assert not arena_env_cfg("ice").arena.straight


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


def _base_sensor(net: list[float], own: list[float]) -> dict[str, object]:
    """Upward forces [N] on each env's base: all of them, and those from two of the robot's own bodies."""

    def history(forces: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(torch=forces[..., None] * torch.tensor([0.0, 0.0, 1.0]))

    data = SimpleNamespace(
        net_normal_forces_w_history=history(torch.tensor(net)[:, None, None]),
        normal_force_matrix_w_history=history(
            torch.tensor(own)[:, None, None, None].expand(-1, 1, 1, 2) / 2
        ),
    )
    return {"contact_forces": SimpleNamespace(data=data)}


BASE = cast(SceneEntityCfg, SimpleNamespace(name="contact_forces", body_ids=[0]))


def test_external_contact_leaves_out_the_robots_own_bodies() -> None:
    sensors = _base_sensor(net=[5.0, 5.0, 0.0], own=[5.0, 0.0, -5.0])
    env = cast(ManagerBasedRLEnv, SimpleNamespace(scene=SimpleNamespace(sensors=sensors)))
    assert oamt_mdp.external_contact(env, 1.0, BASE)[:, 0].tolist() == [False, True, True]


def test_a_fall_or_divergence_without_base_contact_sets_the_termination_label() -> None:
    # standing, low, tilted, diverged
    pos = [[0.0, 0, 0.5], [0.0, 0, 0.15], [0.0, 0, 0.5], [math.nan, 0, 0.5]]
    up, side = [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]
    env = _env("snow", pos, [up, up, side, up])
    env.scene.sensors = _base_sensor(net=[0.0] * 4, own=[0.0] * 4)
    assert ended(env, 1.0, BASE)[:, 0].tolist() == [False, True, True, True]
    env.scene.sensors = _base_sensor(net=[5.0] * 4, own=[0.0] * 4)
    assert ended(env, 1.0, BASE).all()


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


def test_the_world_model_arena_records_and_rewards_what_rough_trains_with_and_falls() -> None:
    arena, rough = arena_env_cfg("ice", world_model=True), BenchRoughEnvCfg()
    assert _weights(arena.rewards) == {
        **_weights(rough.rewards),
        "track_ang_vel_z_exp": 1.0,
        "dof_acc_l2": -2.5e-8,
        "termination_penalty": -2000.0,
    }
    for group in ("state", "goal", "labels"):
        assert (
            _terms(getattr(arena.observations, group)).keys()
            == _terms(getattr(rough.observations, group)).keys()
        )
    group = arena.observations.labels  # ty: ignore[missing-attribute]
    labels = {
        name: term.func
        for name, term in _terms(group).items()
        if isinstance(term, ObservationTermCfg)
    }
    assert labels.pop("base_contact") is ended
    assert set(labels.values()) == {oamt_mdp.external_contact}
    assert arena.terminations.base_contact.func is oamt_mdp.external_illegal_contact
    assert arena.rewards.undesired_contacts.func is oamt_mdp.undesired_contacts
    assert arena.compute_final_obs
    with pytest.raises(ValueError, match="needs Newton"):
        arena_env_cfg("gravel", world_model=True)


def test_training_in_the_arena_commands_and_rewards_what_the_benchmark_does() -> None:
    train, rough = arena_train_env_cfg("mud"), BenchRoughEnvCfg()
    assert class_to_dict(train.commands) == class_to_dict(rough.commands)
    assert _weights(train.rewards) == {
        **_weights(rough.rewards),
        "dof_acc_l2": -2.5e-8,
        "termination_penalty": -200.0,
    }


def test_only_the_learning_arena_on_a_flush_ground_sends_robots_onto_the_frame() -> None:
    learning = arena_env_cfg("snow", world_model=True).arena
    assert learning.margin < 0.0 and learning.reach == learning.border
    for cfg in (arena_env_cfg("snow"), arena_env_cfg("water", world_model=True)):
        assert (cfg.arena.margin, cfg.arena.reach) == (ArenaCfg().margin, 0.0)


def test_the_g1_walks_the_paths_and_profiles_that_go_forward_only() -> None:
    paths = cast(ArenaPathCommandCfg, paths_env_cfg("ice", "G1").commands.base_velocity).paths
    assert set(paths) == {"square_left", "square_right", "circle_left", "circle_right"}
    profiles = cast(ArenaProfileCommandCfg, profiles_env_cfg("ice", "G1").commands.base_velocity)
    assert set(profiles.profiles) == set(PROFILES) - {"backward", "sideways"}


def test_every_path_and_profile_tracked_exactly_stays_inside_the_arena() -> None:
    arena = ArenaCfg()
    reach = arena.size / 2 - arena.margin
    assert all(math.hypot(x, y) <= reach for p in PATHS.values() for x, y in p.waypoints)
    track = [xy for p in PROFILES.values() for xy in exact_track(p, spacing=0.01)]
    # the circles reach it exactly, give or take the integration's error
    assert max(math.hypot(x, y) for x, y in track) <= reach + 0.01
