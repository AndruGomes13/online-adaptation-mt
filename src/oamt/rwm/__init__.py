"""Robotic World Model (RWM, RWM-U) from upstream.

`algorithms/`, `extensions/`, `env/differentiable_task.py` and `storage/` are `leggedrobotics/rsl_rl_rwm` 5d96888,
ruff-formatted (compare with `diff -w`): `rsl-rl-lib-extras` has no MBPO. `MBPOPPO` turns Isaac Lab's `final_obs`, a
dict filled only on reset steps, into a TensorDict, from which a done env's labels come: read after the reset, the
cleared contact history made them 0. The other modules follow `leggedrobotics/robotic_world_model` 1a603a1; `velocity.py`
adds the `joint_pos_stand_still` reward.
"""
