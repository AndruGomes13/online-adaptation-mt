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
