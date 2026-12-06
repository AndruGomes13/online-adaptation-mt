"""The strip benchmark: a flat strip and deep, firm sand at four speeds.

Run: `uv run experiments/strip_suite.py <run>/model_1499.pt ppo_flat [--task <the policy's training task>]`
"""

from dataclasses import replace

from oamt.strip.experiment import Condition, run_experiment

FLAT = Condition(
    speeds=(0.25, 0.5, 0.75, 1.0),
    repeats=4,
    seed=42,
    num_envs=16,
    physics="newton_mjwarp",
    strip={
        "ground": "flat",
        "pit_length": 2.0,
        "pit_width": 1.2,
        "pit_depth": 0.1,
        "ramp_length": 0.3,
        "side_ramp_length": 0.0,
        "spawn_gap": 1.5,
        "finish_margin": 0.5,
        "max_time": 30.0,
        "elevated": False,
    },
)
CONDITIONS = {
    "flat": FLAT,
    # one sand condition keeps a run near an hour (a sand crossing takes up to ~5 min): deep, firm sand
    "firm_20cm": replace(
        FLAT, num_envs=1, strip=FLAT.strip | {"ground": "firm_sand", "pit_depth": 0.2}
    ),
}

if __name__ == "__main__":
    run_experiment("strip_suite", CONDITIONS)
