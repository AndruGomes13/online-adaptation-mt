"""The benchmark's conditions exist as tasks, its runs resume, and its result files load as flat tables."""

import json
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "benchmark"))

import run
from results import load
from suite import Condition, conditions


@pytest.mark.parametrize("robot", ["AnymalD", "G1"])
def test_every_condition_is_a_registered_task(robot: str) -> None:
    missing = {c.task for c in conditions(robot).values()} - set(gym.registry)
    assert not missing


def test_results_load_as_one_row_per_episode_segment_and_curve_bin(tmp_path: Path) -> None:
    result = {
        "condition": {
            "name": "long_ice",
            "family": "long",
            "ground": "ice",
            "task": "T",
            "friction": None,
        },
        "policy": {"method": "ppo", "train_seed": 0, "conditions": ["*"], "real_steps": 5},
        "eval": {"seed": 42, "backend": "NewtonCfg", "commit": "abc"},
        "episodes": [
            {"env": 0, "success": True, "segments": [{"name": "turn"}, {"name": "stop"}]},
            {
                "env": 1,
                "success": False,
                "speed_error_curve_x_m": [0.0, 0.25],
                "speed_error_curve_mps": [0.1, 0.2],
            },
        ],
    }
    (tmp_path / "long_ice").mkdir()
    (tmp_path / "long_ice" / "ppo.json").write_text(json.dumps(result))
    tables = load(tmp_path)
    assert [r["success"] for r in tables["episodes"]] == [True, False]
    assert tables["episodes"][0]["real_steps"] == 5
    assert "segments" not in tables["episodes"][0] and "conditions" not in tables["episodes"][0]
    assert [(r["episode"], r["name"]) for r in tables["segments"]] == [(0, "turn"), (0, "stop")]
    assert [(r["x_m"], r["speed_error_mps"]) for r in tables["curve"]] == [(0.0, 0.1), (0.25, 0.2)]


def test_a_run_resumes_after_a_failure_and_refreshes_the_policys_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = {name: Condition("strip", "ice", name) for name in ("good", "bad")}
    monkeypatch.setattr(run, "conditions", lambda robot: suite)
    ran: list[str] = []
    broken = {"bad"}

    def fake_eval(command: list[str], *, check: bool) -> None:
        task, output = command[3], Path(command[-1].removeprefix("--output="))
        ran.append(task)
        output.write_text("{")  # what a crash leaves behind
        if task in broken:
            raise subprocess.CalledProcessError(1, command)
        output.write_text(json.dumps({"seed": 42, "results": {"policy": {"episodes": []}}}))

    monkeypatch.setattr(subprocess, "run", fake_eval)
    (tmp_path / "model.pt").touch()
    manifest = tmp_path / "policies.yaml"
    policy = f"method: ppo, train_seed: 0, robot: AnymalD, checkpoint: {tmp_path}/model.pt"

    manifest.write_text(f"[{{{policy}}}]")
    with pytest.raises(SystemExit, match="bad: ppo-s0"):
        run.main(manifest, out=tmp_path / "out")
    assert [p.parent.name for p in tmp_path.rglob("ppo*.json")] == ["good"]

    broken.clear()
    manifest.write_text(f"[{{{policy}, real_steps: 5}}]")
    run.main(manifest, out=tmp_path / "out")
    assert ran == ["good", "bad", "bad"]
    results = [json.loads(p.read_text()) for p in tmp_path.rglob("ppo*.json")]
    assert [r["policy"]["real_steps"] for r in results] == [5, 5]

    suite["good"] = Condition("strip", "ice", "good", ("--num-envs=2",))
    with pytest.raises(SystemExit, match="raise VERSION"):
        run.main(manifest, out=tmp_path / "out")
