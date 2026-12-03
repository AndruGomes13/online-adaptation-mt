# Upstream provenance and deviations

Ported from `leggedrobotics/rsl_rl_rwm` main 18eebcd (2026-01-10) and `leggedrobotics/robotic_world_model` master
82147f9 (2026-10-29), onto `rsl-rl-lib` 6.0.0 and Isaac Lab 3.0.0. File names mirror upstream; the files are
ruff-formatted, so compare with `diff -w` or format upstream first.

| here | upstream | status |
|---|---|---|
| `modules/system_dynamics.py`, `modules/architectures/{mlp,rnn}.py` | `rsl_rl/modules/system_dynamics.py`, `rsl_rl/modules/architectures/` | verbatim (import path only) |
| `storage/replay_buffer.py` | `rsl_rl/storage/replay_buffer.py` | verbatim |
| `algorithms/mbpo_ppo.py` | `rsl_rl/algorithms/mbpo_ppo.py` | adapted, see below |
| `runners/mbpo_on_policy_runner.py` | `rsl_rl/runners/mbpo_on_policy_runner.py` | adapted, see below |
| `envs/manager_based_mbrl_env.py`, `envs/anymal_d_manager_based_mbrl_env.py` | `mbrl/envs/manager_based_mbrl_env.py`, `config/anymal_d/envs/anymal_d_manager_based_mbrl_env.py` | verbatim except `.torch` on asset data |
| `cfg.py` | `mbrl/rl/rsl_rl/rl_cfg.py` | adapted to rsl_rl 6 config classes |
| (none) | `rsl_rl/storage/rollout_storage.py` `valid_env_mask` | dropped: upstream never sets the mask to False, so it was dead code |
| (none) | `rsl_rl/modules/plotter.py`, `wandb_utils.add_figure` | not ported (figures); the autoregressive error scalars are kept |
| (none) | `scripts/reinforcement_learning/model_based/` (offline trainer) | not ported; decide after showing the MBPO runner with zero real envs works |

## Deviations in `algorithms/mbpo_ppo.py`

- rsl_rl 6 splits the actor-critic into `actor` and `critic` models with a separate `RolloutStorage`; the constructor
  takes `(actor, critic, storage, imagination_storage, system_dynamics, state_normalizer, action_normalizer, ...)` and
  `construct_algorithm` (a static hook in rsl_rl 6) builds them from the config. The imagination storage holds only
  the `policy` observation group, so `obs_groups` must reference nothing else.
- `policy_learning_rate` is rsl_rl 6's `learning_rate` (same meaning).
- `process_env_step` returns the step dict rsl_rl 6's logger sums per episode; `self.policy.reset` became
  `actor.reset` and `critic.reset`.
- `compute_returns(imagination=True)` and `update(imagination=True)` run rsl_rl 6's own `PPO.compute_returns` /
  `PPO.update` with `self.storage` pointed at the imagination storage, or at `_CombinedStorage`, a view that yields
  real and imagination mini-batches concatenated. Upstream copied the whole PPO update to swap the generator.
- `save`/`load` are the rsl_rl 6 hooks (`alg.save()` dict, `alg.load(loaded_dict, load_cfg, strict)`); the dynamics
  model and its optimizer are added there, and `load_system_dynamics` / `system_dynamics_load_path` moved from the
  runner config to the algorithm (the runner no longer owns loading).
- `RolloutStorage.add_transitions` → `add_transition`; the `imagination_infos` list is created once in the runner
  (601bbfa: upstream only created it inside the imagination branch and crashed during pretraining).

## Deviations in `runners/mbpo_on_policy_runner.py`

- `learn` is rsl_rl 6's loop plus the upstream additions (dynamics warm-up gating, `fill_history_buffer`,
  `update_system_dynamics`, `imagine`); logging goes through rsl_rl 6's `Logger`: dynamics losses as
  `Loss/system_dynamics_*`, imagination statistics and the autoregressive error as `stats_dict` entries.
  Upstream's PCA and trajectory figures are not reproduced.
- The imagination env attributes are wired in `__init__` instead of `_construct_algorithm`.
- Checkpoints: during the warm-up the policy transition is discarded (upstream kept `act()` without storing too).

## Upstream quirk fixed

- `anymal_d_manager_based_mbrl_env.py`: upstream computed `joint_acc = (joint_vel - last_obs["policy"][:, 12:24]) / dt`,
  and slice 12:24 of the policy observation is `joint_pos_rel`, so the "acceleration" was velocity minus position.
  The port now differences against the previous imagined `joint_vel` (zero after a reset, as in the simulator).
  A/B, one seed, finetune with penalty -1 from the same pretrain checkpoint, `oamt-eval` 1024 envs x 2 episodes:
  fall rate 0.312 (upstream term) vs 0.368 (fixed), returns 15.20 vs 14.32. The same upstream-term policy scored
  0.279 in an earlier eval of the same checkpoint, so the difference is within single-seed eval noise. The imagined
  `dof_acc_l2` term is about half as large with the fix.
