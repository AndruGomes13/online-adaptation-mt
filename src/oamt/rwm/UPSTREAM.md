# Upstream provenance and deviations

Ported from upstream's v2.0 release of 2026-12-06, `leggedrobotics/rsl_rl_rwm` 56a06d5 and
`leggedrobotics/robotic_world_model` 1a603a1 (cited by commit: upstream moves its release tags), onto `rsl-rl-lib`
6.0.0 and Isaac Lab 3.0.0. Upstream ships the algorithm inside a fork of rsl_rl (`rsl-rl-lib-extras`); here the four
files it adds are vendored, and the stock rsl_rl 6.0.0 `OnPolicyRunner`, `PPO` and `RolloutStorage` run them
unchanged. The files are ruff-formatted, so compare with `diff -w` or format upstream first.

| here | upstream | status |
|---|---|---|
| `algorithms/mbpo_ppo.py` | `rsl_rl_rwm` `rsl_rl/algorithms/mbpo_ppo.py` | two adaptations, below |
| `extensions/recurrent_dynamics.py` | `rsl_rl_rwm` `rsl_rl/extensions/recurrent_dynamics.py` | verbatim (import paths only) |
| `env/differentiable_task.py` | `rsl_rl_rwm` `rsl_rl/env/differentiable_task.py` | verbatim |
| `storage/replay_buffer.py` | `rsl_rl_rwm` `rsl_rl/storage/replay_buffer.py` | verbatim; rsl_rl 6.0.0's own (used by SAC) is older |
| `velocity.py` | `robotic_world_model` `tasks/velocity/rwm.py` | plus the `joint_pos_stand_still` reward, below |
| `cfg.py` | `robotic_world_model` `rsl_rl/rwm_cfg.py`, `tasks/velocity/rwm_cfg.py` | class names fully qualified; no `final_obs_every_step` |
| `oamt/tasks/anymal_d/{common,rwm}.py` | `robotic_world_model` `tasks/velocity/config/anymal_d/` | joints pinned by name (`common.JOINT_NAMES`) instead of `joint_ordering="physx"`, the same order |
| `oamt/tasks/g1/rwm.py` | `robotic_world_model` `tasks/velocity/config/g1/` | as upstream, on Isaac Lab 3.0's identical G1 asset and rewards |
| `env/dataset_env.py` | `robotic_world_model` `envs/dataset_env.py` | verbatim (import paths only) |
| `oamt/cli/rwm.py` `offline` | `robotic_world_model` `scripts/train_offline.py` | a cyclopts command; dataset and ensemble are arguments |
| `oamt/cli/rwm.py` `record` | (none: upstream ships its datasets) | writes upstream's CSV format, below |
| (none) | `robotic_world_model` Visualize runner, pretrained models and datasets | not ported |

## Adaptations in `algorithms/mbpo_ppo.py`

- **Reset-only `final_obs`.** Upstream requires `extras["final_obs"]` for every env on every step, captured before
  resets and interval events (`final_obs_every_step`). Isaac Lab removed that option before 3.1 (isaac-sim/IsaacLab
  #9214); 3.0.0 and 3.1 fill `final_obs` only on steps with a reset (`compute_final_obs`), for every env, and leave
  the last one in `extras` on the other steps. `process_env_step` reads it on steps with a reset and otherwise takes
  the returned observations, which are the successors when nothing reset. What is lost: a push on a step without a
  reset is not flagged as a `window_break`, so a forecast window may run across it (pushes come every 10-15 s).
  Upstream treats pushes the same way since rsl_rl #308 made SHAC accept done-only `final_obs`. The labels are read
  before the reset, which is the point: the contact sensor's history is cleared by the reset, so labels read
  after it were always 0 (the termination bug of the v1 port).
- **Checkpoint selection from the train CLI.** Isaac Lab 3.0.0's `oamt-train --checkpoint` passes PPO's fixed
  selection (`actor`, `critic`, `iteration`, ...), with no `world_model` key and the policy loaded even when
  `load_policy=False`. `load` replaces such a selection with `get_default_load_cfg()` and the optimizer choice, which
  is what Isaac Lab 3.1 passes.
- `**kwargs: Any` became `**kwargs: object` (the project bans `typing.Any`).

## Addition in `velocity.py`

- `joint_pos_stand_still` (`oamt.tasks.mdp`), the stand-still penalty every ANYmal-D task here trains with: the sum
  of `|joint_pos_rel|` while the command norm is below the threshold, read from the state and the goal.

## Using a phase-2 checkpoint

The Imagination runner config has `load_policy=False`, so loading a checkpoint through it loads no policy. Play or
evaluate a phase-2 policy through any other task (`Oamt-Velocity-Flat-AnymalD-WorldModel`, `Oamt-Velocity-Flat-G1`,
the bench tasks).

## RWM-U offline data

Upstream ships one dataset per robot (10000 steps of one robot under a phase-1 policy, recorded on Newton) and no
recorder. `oamt-rwm record` writes the same format from any checkpoint on a `-WorldModel` task: a row per control
step holding the state, the policy action that led to it and the labels observed with it. Episodes are given a time
limit beyond the recording, so the only breaks are falls, whose row is the state and labels before the reset (the
same reset-only `final_obs` as above); `DatasetEnv` ends a segment there.
