# Upstream provenance and deviations

Ported from upstream's v2.0 release of 2026-12-06, `leggedrobotics/rsl_rl_rwm` 56a06d5 and
`leggedrobotics/robotic_world_model` 1a603a1, updated to `rsl_rl_rwm` 5d96888 (`rsl-rl-lib-extras` 6.0.0.2,
2026-12-07); cited by commit, since upstream moves its release tags. The port runs on `rsl-rl-lib` 6.0.0 and Isaac Lab
3.0.0. Upstream ships the algorithm inside a fork of rsl_rl (`rsl-rl-lib-extras`); here the four files it adds are
vendored, and the stock rsl_rl 6.0.0 `OnPolicyRunner`, `PPO` and `RolloutStorage` run them unchanged. The files are
ruff-formatted, so compare with `diff -w` or format upstream first.

| here | upstream | status |
|---|---|---|
| `algorithms/mbpo_ppo.py` | `rsl_rl_rwm` `rsl_rl/algorithms/mbpo_ppo.py` | adaptations, below |
| `extensions/recurrent_dynamics.py` | `rsl_rl_rwm` `rsl_rl/extensions/recurrent_dynamics.py` | verbatim (import paths only) |
| `env/differentiable_task.py` | `rsl_rl_rwm` `rsl_rl/env/differentiable_task.py` | verbatim |
| `storage/replay_buffer.py` | `rsl_rl_rwm` `rsl_rl/storage/replay_buffer.py` | verbatim; rsl_rl 6.0.0's own (used by SAC) is older |
| `velocity.py` | `robotic_world_model` `tasks/velocity/rwm.py` | plus the `joint_pos_stand_still` reward, below |
| `cfg.py` | `robotic_world_model` `rsl_rl/rwm_cfg.py`, `tasks/velocity/rwm_cfg.py` | class names fully qualified; no `final_obs_every_step` |
| `oamt/tasks/anymal_d/{common,rwm}.py` | `robotic_world_model` `tasks/velocity/config/anymal_d/` | joints pinned by name (`common.JOINT_NAMES`) instead of `joint_ordering="physx"`, the same order |
| `oamt/tasks/g1/rwm.py` | `robotic_world_model` `tasks/velocity/config/g1/` | as upstream, on Isaac Lab 3.0's identical G1 asset and rewards |
| `env/dataset_env.py` | `robotic_world_model` `envs/dataset_env.py` | episodes end at file ends, below |
| `oamt/cli/rwm.py` `offline` | `robotic_world_model` `scripts/train_offline.py` | a cyclopts command; dataset and ensemble are arguments |
| `oamt/cli/rwm.py` `record` | (none: upstream ships its datasets) | writes upstream's CSV format, below |
| (none) | `robotic_world_model` Visualize runner, pretrained models and datasets | not ported |

## Adaptations in `algorithms/mbpo_ppo.py`

- **`final_obs` as a dict.** Isaac Lab 3.0.0 fills `extras["final_obs"]` only on steps with a reset, as a dict of
  observation groups; upstream's `_physical_successors` (6.0.0.2) reads it as a TensorDict, so it is converted
  first. As upstream, done envs take their successor from `final_obs` and the others from the returned observations,
  so pushes enter the world model's targets as dynamics; only `DatasetEnv` sets `final_obs_every_step`. The labels
  of a done env are read before the reset: the contact sensor's history is cleared by the reset, so labels read
  after it were always 0 (the termination bug of the v1 port).
- **Checkpoint selection from the train CLI.** Isaac Lab 3.0.0's `oamt-train --checkpoint` passes PPO's fixed
  selection (`actor`, `critic`, `iteration`, ...), with no `world_model` key and the policy loaded even when
  `load_policy=False`. `load` replaces such a selection with `get_default_load_cfg()` and the optimizer choice, which
  is what Isaac Lab 3.1 passes.
- **`anchor_weight`** holds the policy's mean actions near those of the policy it starts from, as a loss in PPO's
  symmetry slot (logged as the symmetry loss).
- **`load_noise_scale`** scales the exploration noise of a loaded policy.
- **`Real/episodes` and `Real/terminations`** are logged each update.
- `**kwargs: Any` became `**kwargs: object` (the project bans `typing.Any`).

## Upstream changes that do not apply

`robotic_world_model` 0b24dad (2026-12-07) moves upstream to Isaac Lab `main` (b394817): new Newton and MuJoCo 4.1
pins, `rsl-rl-lib-extras` as a direct dependency, and `compute_final_obs` on the runner config. This port installs
the Isaac Lab 3.0.0 release, whose env config holds `compute_final_obs` (set by the RWM tasks), with the Newton and
MuJoCo it resolves, and vendors the algorithm instead of depending on `rsl-rl-lib-extras`.

## Addition in `velocity.py`

- `joint_pos_stand_still` (`oamt.tasks.mdp`), the stand-still penalty every ANYmal-D task here trains with: the sum
  of `|joint_pos_rel|` while the command norm is below the threshold, read from the state and the goal.

## Using a phase-2 checkpoint

The Imagination runner config has `load_policy=False`, so loading a checkpoint through it loads no policy. Play or
evaluate a phase-2 policy through any other task (`Oamt-Velocity-Flat-AnymalD-WorldModel`, `Oamt-Velocity-Flat-G1`,
the bench tasks).

## RWM-U offline data

Upstream ships one dataset per robot (10000 steps of one robot under a phase-1 policy, recorded on Newton) and no
recorder. `oamt-rwm record` writes the same columns from any checkpoint on a `-WorldModel` task: a row per control
step holding the state, the policy action that led to it and the labels observed with it. It writes one file per
episode, `state_action_data_<env>_<episode>.csv`, whose last row is the state and labels before the reset (the same
reset-only `final_obs` as above). Episodes get a time limit beyond the recording, but a task may end them sooner:
the arena at its time limit, when the robot leaves it, falls (`fell`) or diverges. A fall sets the termination label;
leaving ends as a time-out, and so does a divergence, whose non-finite row is not written.

`DatasetEnv` deviates from upstream in two ways. Each file's last row ends an episode (a time-out), and so does a set
termination label (a termination): upstream concatenates the files and splits them into equal segments, so a segment could run
from one recorded robot into the next. And no transition starts on an episode's last row: after an episode ends, an
environment moves on to the next episode's first row, and a segment or random start on a last row moves past it.
Upstream stays on the row before the reset, so its next transition joined two episodes.
