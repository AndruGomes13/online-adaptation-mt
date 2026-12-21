"""Hand-set latent offsets on ice against the unchanged controller, as counts over the eval seeds.

    python experiments/headroom/l/offsets_report.py <results>/v3 <rma seed> [--seeds 8201 8202] [--prefix sweep_]

One markdown row per policy whose method starts with the prefix: falls in the ice arena, mean targets reached there,
ice paths finished, fallen and stuck, and falls on rough tiles where they were run. Standard library only.
"""

import json
import sys
from pathlib import Path


def episodes(results: Path, condition: str, method: str, rma: str, seeds: list[str]) -> tuple[list[dict], list[float]]:
    rows, targets = [], []
    for seed in seeds:
        files = list((results / condition).glob(f"{method}-s{rma}-*-e{seed}.json"))
        if len(files) != 1:
            return [], []
        loaded = json.loads(files[0].read_text())
        rows += loaded["episodes"]
        targets += [v for k, v in loaded["summary"].get("episode_metrics", {}).items() if "targets_reached" in k]
    return rows, targets


def main(results: str, rma: str, seeds: list[str], prefix: str) -> None:
    root = Path(results)
    methods = sorted({f.name.split(f"-s{rma}-")[0] for f in (root / "arena_ice").glob(f"{prefix}*-s{rma}-*")})
    print("| Policy | Arena falls | Mean targets | Paths finished | Path falls | Paths stuck | Rough tiles falls |")  # noqa: T201
    print("|---|---|---|---|---|---|---|")  # noqa: T201
    for method in methods:
        arena, targets = episodes(root, "arena_ice", method, rma, seeds)
        paths, _ = episodes(root, "paths_ice", method, rma, seeds)
        tiles, _ = episodes(root, "tiles_physx", method, rma, seeds)
        if not arena or not paths:
            continue
        count = lambda rows, test: f"{sum(test(e) for e in rows)} / {len(rows)}"  # noqa: E731
        print(  # noqa: T201
            f"| {method} | {count(arena, lambda e: e['fell'])} | {sum(targets) / len(targets):.2f} "
            f"| {count(paths, lambda e: e['success'])} | {count(paths, lambda e: e['fell'])} "
            f"| {count(paths, lambda e: e['outcome'] == 'stuck')} "
            f"| {count(tiles, lambda e: e['fell']) if tiles else '–'} |"
        )


if __name__ == "__main__":
    args = sys.argv[1:]
    seeds, prefix = ["8201", "8202"], "sweep_"
    if "--prefix" in args:
        prefix = args[args.index("--prefix") + 1]
    if "--seeds" in args:
        seeds = [a for a in args[args.index("--seeds") + 1 :] if a.isdigit()]
    main(args[0], args[1], seeds, prefix)
