"""The benchmark's result files as flat tables. Standard library only, so it runs anywhere the files are.

tables = load(Path("logs/benchmark/v3"))
df = pandas.DataFrame(tables["episodes"])
df.groupby(["method", "condition"]).success.mean()
"""

import json
from pathlib import Path

Row = dict[str, object]
# lists inside an episode, each loaded as a table of its own
NESTED = ("segments", "speed_error_curve_mps", "speed_error_curve_x_m")


def load(results: Path) -> dict[str, list[Row]]:
    """Three tables; every row also has its policy's and condition's fields.

    - `episodes`: one row per episode, numbered by `episode` within its file.
    - `segments`: one row per segment of a tracking profile.
    - `curve`: one row per distance bin `x_m` of a strip crossing, with its `speed_error_mps`.
    """
    tables: dict[str, list[Row]] = {"episodes": [], "segments": [], "curve": []}
    for path in sorted(results.rglob("*.json")):
        data = json.loads(path.read_text())
        condition, evaluation = data["condition"], data["eval"]
        about = {k: v for k, v in data["policy"].items() if k != "conditions"} | {
            "condition": condition["name"],
            "family": condition["family"],
            "ground": condition["ground"],
            "friction": condition.get("friction"),
            "eval_seed": evaluation["seed"],
            "backend": evaluation["backend"],
            "commit": evaluation["commit"],
        }
        for number, episode in enumerate(data["episodes"]):
            if clash := about.keys() & episode.keys():
                raise ValueError(
                    f"{path}: the policy, condition or eval fields {sorted(clash)} are episode fields too"
                )
            row = about | {"episode": number}
            tables["episodes"].append(row | {k: v for k, v in episode.items() if k not in NESTED})
            tables["segments"] += [row | segment for segment in episode.get("segments", [])]
            tables["curve"] += [
                row | {"x_m": x, "speed_error_mps": error}
                for x, error in zip(
                    episode.get("speed_error_curve_x_m", []),
                    episode.get("speed_error_curve_mps", []),
                    strict=True,
                )
            ]
    return tables
