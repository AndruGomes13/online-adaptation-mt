"""Pick hand-set latent offsets from a sweep's results on one eval seed, for confirmation on fresh seeds.

    python experiments/headroom/l/pick_offset.py <results>/v3 <sweep dir> <rma seed> [--seed 8101] [--keep 3]

The rule, fixed before the sweeps of RMA seeds 43 and 44 ran: rank the candidates by falls in the ice arena on the
picking seed, ties by falls on ice paths, then by paths finished; keep the best `--keep` and the unchanged controller.
Writes `<sweep dir>/picked.yaml`, a benchmark manifest, and prints the ranking. Standard library only.
"""

import json
import sys
from pathlib import Path


def main(results: str, sweep: str, rma: str, seed: int = 8101, keep: int = 3) -> None:
    rows = []
    for arena in sorted(Path(results, "arena_ice").glob(f"sweep_*-s{rma}-*-e{seed}.json")):
        method = arena.name.split(f"-s{rma}-")[0]
        [paths] = Path(results, "paths_ice").glob(f"{method}-s{rma}-*-e{seed}.json")
        a, p = (json.loads(f.read_text())["episodes"] for f in (arena, paths))
        rows.append(
            (sum(e["fell"] for e in a), sum(e["fell"] for e in p), -sum(e["success"] for e in p), method)
        )
    rows.sort()
    for arena_falls, path_falls, finished, method in rows:
        print(f"{method:16s} arena falls {arena_falls:3d}  path falls {path_falls:3d}  paths finished {-finished:3d}")  # noqa: T201
    picked = ["sweep_none"] + [r[3] for r in rows if r[3] != "sweep_none"][:keep]
    Path(sweep, "picked.yaml").write_text(
        "".join(
            f"- {{method: {m}, train_seed: {rma}, robot: AnymalD, checkpoint: {sweep}/{m}.pt}}\n" for m in picked
        )
    )
    print("picked:", *picked)  # noqa: T201


if __name__ == "__main__":
    args = sys.argv[1:]
    options = {args[i].lstrip("-"): int(args[i + 1]) for i in range(3, len(args), 2)}
    main(*args[:3], **options)
