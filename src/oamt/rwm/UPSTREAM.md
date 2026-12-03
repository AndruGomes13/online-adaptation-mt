# Upstream provenance and deviations

Ported from `leggedrobotics/rsl_rl_rwm` main 18eebcd (2026-01-10) and `leggedrobotics/robotic_world_model` master
82147f9 (2026-10-29), onto `rsl-rl-lib` 6.0.0 and Isaac Lab 3.0.0. File names mirror upstream; the files are
ruff-formatted, so compare with `diff -w` or format upstream first.

| here | upstream | status |
|---|---|---|
| `modules/system_dynamics.py`, `modules/architectures/{mlp,rnn}.py` | `rsl_rl/modules/system_dynamics.py`, `rsl_rl/modules/architectures/` | verbatim (import path only) |
| `storage/replay_buffer.py` | `rsl_rl/storage/replay_buffer.py` | the ring is ordered oldest first before sampling (below) |
| `algorithms/mbpo_ppo.py` | `rsl_rl/algorithms/mbpo_ppo.py` | adapted, see below |
| `runners/mbpo_on_policy_runner.py` | `rsl_rl/runners/mbpo_on_policy_runner.py` | adapted, see below |
| `envs/manager_based_mbrl_env.py`, `envs/anymal_d_manager_based_mbrl_env.py` | `mbrl/envs/manager_based_mbrl_env.py`, `config/anymal_d/envs/anymal_d_manager_based_mbrl_env.py` | verbatim except `.torch` on asset data and the `joint_acc` fix below |
| `cfg.py` | `mbrl/rl/rsl_rl/rl_cfg.py` | adapted to rsl_rl 6 config classes |
| `oamt/tasks/mdp.py` `body_contact` | `mbrl/envs/mdp/observations.py` `body_contact` | contact and termination labels from normal forces (`net_normal_forces_w_history`), as Isaac Lab 3's base-contact termination reads them; upstream used the full contact force |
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
  model and its optimizer are added there; the algorithm performs the load (`load_system_dynamics` and
  `system_dynamics_load_path` stay on the runner config), and `learn` refuses to start when the load was requested
  but no checkpoint was given.
- rsl_rl 6's `PPO.update` refreshes the observation normalizers from the real rollout; upstream never refreshed
  them (its `process_env_step` dropped that call). No effect while `obs_normalization` is off, as in every config.
- `RolloutStorage.add_transitions` → `add_transition`.

## Deviations in `runners/mbpo_on_policy_runner.py`

- `learn` is rsl_rl 6's loop plus the upstream additions (dynamics warm-up gating, `fill_history_buffer`,
  `update_system_dynamics`, `imagine`); logging goes through rsl_rl 6's `Logger`: dynamics losses as
  `Loss/system_dynamics_*`, imagination statistics and the autoregressive error as `stats_dict` entries.
  Upstream's PCA and trajectory figures are not reproduced.
- The imagination env attributes are wired in `__init__` instead of `_construct_algorithm`.
- The `imagination_infos` list is created once, up front (601bbfa: upstream only created it inside the
  imagination branch and crashed during pretraining).

## Deviations in `storage/replay_buffer.py`

- Once the ring buffer has wrapped, sampling works on a copy ordered oldest first. Upstream sampled windows
  straight from the ring, so a window crossing the write position joined the newest steps onto data a full
  buffer older (about 4 % of training windows at 1000 slots and 40-step windows, most 400-step evaluation
  windows).

## Omitted from rsl_rl 6's `learn`

- The tensor-valued `max_episode_length` branch of `init_at_random_ep_len` and the `release_cuda_graphs()` cleanup:
  both no-ops for the manager-based env on one GPU.

## Upstream behaviour kept (candidates for later A/B runs)

- In imagination the GRU never sees its history: `imagine()` resets the model and cuts the history to one step
  whenever the real env's `common_step_counter > 0`, which is always, so every rollout and every imagined reset
  starts from a zero hidden state and a single input, while training and evaluation warm the GRU up on the full
  history.
- Replay windows are only kept from crossing base-contact terminations; time-out resets are not marked.
- The autoregressive error is skipped until the replay buffer holds a full evaluation window (upstream logged
  0 / 0 on the zero-padded buffer).

## Upstream quirk fixed

- `anymal_d_manager_based_mbrl_env.py`: upstream computed `joint_acc = (joint_vel - last_obs["policy"][:, 12:24]) / dt`,
  and slice 12:24 of the policy observation is `joint_pos_rel`, so the "acceleration" was velocity minus position.
  The port differences against the joint velocity of the state the policy observed, taken from the history the
  dynamics model used, so it is exact after imagination resets too. A/B, one seed each, finetune with penalty -1
  from the same pretrain checkpoint, `oamt-eval` 1024 envs x 2 episodes: fall rate 0.312 and return 15.2 with the
  upstream term, 0.429 and 11.0 with the fix. Kept for correctness; more seeds would be needed to call the gap real.
