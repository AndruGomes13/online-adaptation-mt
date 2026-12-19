"""Shared by the safe-eps scripts: policy specs, and CSVs whose first `#` line records their making."""

from __future__ import annotations

import csv
from pathlib import Path


def commit() -> str:
    """The code's commit: the repo's `COMMIT` file, written where the code is synced without git."""
    path = Path(__file__).resolve().parents[2] / "COMMIT"
    return path.read_text().strip() if path.exists() else "unknown"


def parse_policy(entry: str) -> tuple[str, str, float]:
    """`label=path@eps` -> (label, path, eps)."""
    label, spec = entry.split("=", 1)
    path, _, eps = spec.rpartition("@")
    return label, path, float(eps)


def is_conditioned(policy: str) -> bool:
    """The eps-conditioned policies are labelled `cond*`; the others are fixed-eps ones."""
    return policy.startswith("cond")


def read_csv(path: Path | str) -> list[dict[str, str]]:
    lines = [line for line in Path(path).read_text().splitlines() if not line.startswith("#")]
    return list(csv.DictReader(lines))


def write_csv(path: Path, rows: list[dict[str, object]], comment: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        if comment:
            f.write(f"# {comment}\n")
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
