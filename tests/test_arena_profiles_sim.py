"""Sim test of the arena tracking profiles; opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_arena_profiles_sim.py."""

import math
import os

import pytest

if os.environ.get("RUN_SIM_TESTS") != "1":
    pytest.skip("sim test; set RUN_SIM_TESTS=1 to run", allow_module_level=True)

from typing import cast

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import resolve_task_config

import oamt.tasks  # noqa: F401
from oamt.arena.profile_env import ProfileEnv
from oamt.arena.profiles import PROFILES, RESPONSE_CAP

DT = 0.02  # [s] the env step
TASK = "Oamt-Arena-Tracking-Foam-AnymalD"


def _commanded(name: str, t: float) -> tuple[tuple[float, float, float], float]:
    """The command of profile `name` at `t` [s], and how far `t` is from where a segment begins or ends."""
    start = 0.0
    for segment in PROFILES[name].segments:
        end = start + segment.duration
        if t < end:
            return segment.command, min(t - start, end - t)
        start = end
    raise AssertionError(f"{name} ended before {t} s")


def test_a_robot_standing_still_runs_every_profile_to_its_end_and_tracks_none() -> None:
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=[])
    env_cfg.scene.num_envs = len(PROFILES)
    with launch_simulation(env_cfg, {}):
        env = cast(ProfileEnv, gym.make(TASK, cfg=env_cfg).unwrapped)
        env.reset()
        # holding the default joint positions
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        first: dict[int, dict[str, object]] = {}
        checked: set[tuple[str, tuple[float, float, float]]] = set()
        with torch.inference_mode():  # as `oamt-eval` rolls out
            while len(first) < env.num_envs:
                env.step(actions)
                # the command the policy acts on next, also in the envs this step reset
                times = (env.episode_length_buf * env.step_dt).tolist()
                commands = env.command_manager.get_command("base_velocity").tolist()
                for name, t, command in zip(PROFILES, times, commands, strict=True):
                    expected, from_edge = _commanded(name, t)
                    if t == 0.0 or from_edge > DT:  # at an edge, rounding picks the segment
                        assert command == pytest.approx(expected)
                        checked.add((name, expected))
                for record in env.extras["episodes"]:
                    first.setdefault(cast(int, record["env"]), record)
        assert checked == {(p.name, s.command) for p in PROFILES.values() for s in p.segments}
        for i, name in enumerate(PROFILES):
            assert first[i]["profile"] == name and first[i]["outcome"] == "done"
            assert first[i]["outcome_time_s"] == pytest.approx(PROFILES[name].duration, abs=0.03)
        segments = cast(list[dict[str, object]], first[0]["segments"])  # turning in place
        for segment in segments[1:]:
            yaw_rate = cast(list[float], segment["command"])[2]
            assert segment["yaw_rate_error_radps"] == pytest.approx(-yaw_rate, abs=0.05)
            assert cast(float, segment["speed_error_mps"]) < 0.05
            assert segment["response_s"] == pytest.approx(RESPONSE_CAP)  # never
        stop = cast(list[dict[str, object]], first[list(PROFILES).index("start_stop")]["segments"])[
            2
        ]
        assert math.isnan(cast(float, stop["response_s"]))  # already standing
        env.reset()  # `oamt-eval` resets between policies, outside inference mode
        env.close()
