"""Every registered task's configs, where a base class of Isaac Lab's can undo what ours sets."""

from dataclasses import fields
from typing import cast

import gymnasium as gym
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg
from isaaclab_tasks.utils import load_cfg_from_registry

import oamt.tasks  # noqa: F401

TASKS = [name for name in gym.registry if name.startswith("Oamt-")]


def test_every_tasks_observations_read_sensors_its_scene_has() -> None:
    missing = {}
    for task in TASKS:
        cfg = cast(ManagerBasedRLEnvCfg, load_cfg_from_registry(task, "env_cfg_entry_point"))
        groups = [g for g in vars(cfg.observations).values() if isinstance(g, ObservationGroupCfg)]
        terms = [t for g in groups for t in vars(g).values() if isinstance(t, ObservationTermCfg)]
        sensors = {t.params["sensor_cfg"].name for t in terms if "sensor_cfg" in t.params}
        missing[task] = {s for s in sensors if getattr(cfg.scene, s, None) is None}
    assert {task: names for task, names in missing.items() if names} == {}


def test_every_task_logs_under_the_name_our_runner_config_declares() -> None:
    wrong = {}
    for task in TASKS:
        cfg = cast(RslRlBaseRunnerCfg, load_cfg_from_registry(task, "rsl_rl_cfg_entry_point"))
        # configclass turns every default into a factory
        declared = next(f for f in fields(cfg) if f.name == "experiment_name").default_factory()
        if type(cfg).__module__.startswith("oamt.") and cfg.experiment_name != declared:
            wrong[task] = cfg.experiment_name
    assert wrong == {}
