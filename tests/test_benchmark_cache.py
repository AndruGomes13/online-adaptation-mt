"""The benchmark resumes only evaluations with matching provenance."""

import json
from pathlib import Path

import pytest
from experiments import benchmark


def test_benchmark_cache_checks_contents_conditions_and_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"first actor")
    calls = []

    def evaluate(command: list[str], *, check: bool) -> None:
        calls.append(command)
        Path(command[-1]).write_text(json.dumps({"results": {}}))

    run = {"condition": ("Task", ["--physics", "ovphysx"])}
    monkeypatch.setattr(benchmark, "conditions", lambda robot: run)
    monkeypatch.setattr(benchmark, "git_commit", lambda: "revision-1")
    monkeypatch.setattr(benchmark.subprocess, "run", evaluate)
    monkeypatch.setattr(benchmark, "summarize", lambda out: None)

    args = [f"policy={checkpoint}"]
    out = tmp_path / "cache"
    benchmark.main(args, out=out)
    benchmark.main(args, out=out)
    assert len(calls) == 1

    checkpoint.write_bytes(b"other actor")
    with pytest.raises(SystemExit, match="different benchmark inputs"):
        benchmark.main(args, out=out)
    checkpoint.write_bytes(b"first actor")

    run["condition"][1][-1] = "newton_mjwarp"
    with pytest.raises(SystemExit, match="different benchmark inputs"):
        benchmark.main(args, out=out)
    run["condition"][1][-1] = "ovphysx"

    monkeypatch.setattr(benchmark, "git_commit", lambda: "revision-2")
    with pytest.raises(SystemExit, match="different benchmark inputs"):
        benchmark.main(args, out=out)
    assert len(calls) == 1


@pytest.mark.parametrize("mutated", ["model.pt", "params/agent.yaml"])
def test_benchmark_does_not_publish_results_if_policy_inputs_change_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutated: str
) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"first actor")
    config = tmp_path / "params" / "agent.yaml"
    config.parent.mkdir()
    config.write_text("actor: first")
    out = tmp_path / "cache"

    def evaluate(command: list[str], *, check: bool) -> None:
        Path(command[-1]).write_text(json.dumps({"results": {}}))
        (tmp_path / mutated).write_text("changed actor")

    monkeypatch.setattr(benchmark, "conditions", lambda robot: {"condition": ("Task", [])})
    monkeypatch.setattr(benchmark, "git_commit", lambda: "revision")
    monkeypatch.setattr(benchmark.subprocess, "run", evaluate)

    with pytest.raises(SystemExit, match="changed during the benchmark"):
        benchmark.main([f"policy={checkpoint}"], out=out)
    assert not (out / "condition.json").exists()
