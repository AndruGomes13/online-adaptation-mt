"""The material strip: each fast ground (no MPM) in a 2 m x 2 m pit, straight-walled except for the water's ramps.

Run: `uv run experiments/material_suite.py <run>/model_1499.pt ppo_flat [--task <the policy's training task>]`
"""

from oamt.strip.experiment import Condition, run_experiment

STRIP: dict[str, float | bool | str] = {
    "pit_length": 2.0,
    "pit_width": 2.0,
    "side_ramp_length": 0.0,
    "spawn_gap": 1.5,
    "finish_margin": 0.5,
    "max_time": 30.0,
    "elevated": False,
}


def material(
    ground: str, depth: float, physics: str = "newton_mjwarp", ramp: float = 0.0
) -> Condition:
    strip = STRIP | {"ground": ground, "pit_depth": depth, "ramp_length": ramp}
    return Condition(
        (0.25, 0.5, 0.75, 1.0), repeats=4, seed=42, num_envs=16, physics=physics, strip=strip
    )


CONDITIONS = {
    "flat": material("flat", 0.10),
    "gravel": material("gravel", 0.05, physics="ovphysx"),  # a stone deep
    "foam": material("foam", 0.10),
    "memory_foam": material("memory_foam", 0.10),
    "ice": material("ice", 0.10),
    "water": material("water", 0.20, ramp=0.6),
    "snow": material("snow", 0.25),
    "mud": material("mud", 0.15),
}

if __name__ == "__main__":
    run_experiment("material_suite", CONDITIONS)
