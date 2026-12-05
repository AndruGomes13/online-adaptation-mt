"""The material strip: each fast ground (no MPM) in a 2 m x 2 m pit, straight-walled except for the water's ramps.

The pits and the strip around them are the material tasks' (`PITS`, `MATERIAL_STRIP`).

Run: `uv run experiments/material_suite.py <run>/model_1499.pt ppo_flat [--task <the policy's training task>]`
"""

from oamt.strip.experiment import Condition, run_experiment
from oamt.strip.layout import MATERIAL_STRIP, PITS


def material(
    ground: str, depth: float, physics: str = "newton_mjwarp", ramp: float = 0.0
) -> Condition:
    strip = MATERIAL_STRIP | {"ground": ground, "pit_depth": depth, "ramp_length": ramp}
    return Condition(
        (0.5, 0.75, 1.0), repeats=4, seed=42, num_envs=16, physics=physics, strip=strip
    )


# gravel on PhysX: MuJoCo Warp drops stone contacts and the stones blow up
CONDITIONS = {"flat": material("flat", 0.10)} | {
    ground: material(ground, depth, "ovphysx" if ground == "gravel" else "newton_mjwarp", ramp)
    for ground, (depth, ramp) in PITS.items()
}

if __name__ == "__main__":
    run_experiment("material_suite", CONDITIONS)
