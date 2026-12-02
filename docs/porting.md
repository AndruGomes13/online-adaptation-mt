# Porting audit: robotic_world_model → online-adaptation-mt

Audit of `AndruGomes13/robotic_world_model` (Isaac Lab 2.3 training + `eval_newton/` Isaac Lab 3 evaluation) for a
rewrite on one Isaac Lab 3 stack. Dated 2026-12-02.

Sources read: `master` (a7064c9), `origin/newton-eval` (0721fcb; #25 and #28 merged there), open PRs #27, #11, #10,
#15, #18, local branches `agent-3`..`agent-6` (uncommitted work in `worktrees/`), `benchmark-rft-wip` (cbc4a05),
`rma` (6c58a6f), `rsl_rl_rwm/` vs upstream `rsl_rl` 3.1.0 and `leggedrobotics/rsl_rl_rwm` main (18eebcd), the
experiment logs under `docs/` in the agent worktrees and the result JSON/CSV under `logs/`.

## 1. Stack facts (verified on this machine, not inferred)

Isaac Lab 3.0.0 (released 2026-10-19; wheel `isaaclab==3.0.0`, inspected in `eval_newton/.venv` and in a scratch
venv) pins `torch==2.11.0`, `warp-lang==1.17.0`, `newton[sim]==1.6.1`, `rsl-rl-lib==5.5.1`; extras `isaacsim`
(`isaacsim[all,extscache]==6.2.0.0`) and `ovphysx` (`ovphysx==0.6.4.72118723`, `ovstage==0.2.1.385922`).

1. **One task config runs on every backend.** `isaaclab_tasks.core.velocity.velocity_env_cfg.RoughPhysicsCfg` is a
   preset group holding `isaacsim_physx`, `ovphysx`, `physx` (auto), `newton_mjwarp`, `newton_kamino` and a
   `default`; the CLI selector `physics=<name>` (`isaaclab_tasks.utils.preset_cli`) or `--physics` on
   `isaaclab.app.launch_simulation` swaps the backend of any config. Sensors pick the backend implementation
   automatically. So Newton eval scenes are plain task variants of the training tasks: **confirmed**.
2. **PhysX no longer needs Isaac Sim.** `isaaclab_ov` provides `OvPhysxCfg`, a kitless PhysX backend
   (`ovphysx` wheel), and `OVRTXRendererCfg` / `--viz newton_rtx`, a kitless RTX renderer. `isaaclab_physx`
   (`PhysxCfg`) is the Isaac Sim/Kit PhysX; it imports `omni.physx` and starts Kit. The launcher refuses to mix
   kitless and Kit runtimes in one process.
3. **Smoke tests on the RTX 5090, driver 595.99.02** (scratch venv, `OMNI_KIT_ACCEPT_EULA=YES`, GPU idle):

   | run (`Isaac-Velocity-Flat-AnymalD`, 1024 envs, 5 it, seed 1) | result |
   |---|---|
   | `physics=ovphysx` | trains, 0.37 s/it (24 steps × 1024 envs ≈ 66k steps/s) |
   | `physics=newton_mjwarp` | trains, 0.33 s/it |
   | `physics=ovphysx --video --viz newton_rtx` (64 envs) | writes `clip_0000.mp4`, h264 1920×1080, 50 frames; first iteration 95 s (shader compile) |
   | `physics=ovphysx` with `rsl-rl-lib==6.0.0` installed over Isaac Lab 3.0.0 | trains, 0.37 s/it, no patch needed |
   | `physics=isaacsim_physx` (Isaac Sim 6.2.0.0, Kit headless, physics only) | trains, 0.37 s/it |
   | `physics=isaacsim_physx --video` (64 envs; injects the headless Kit visualizer, RTX render, the path that crashed Isaac Sim 5.1's `librtx.scenedb`) | **no crash**: writes `clip_0000.mp4`, h264 1280×720, 50 frames, 3.3 s first iteration |

   Both render paths work on driver 595.99.02. Kitless rendering does not go through `librtx.scenedb` at all, so
   video needs no Isaac Sim; the Isaac Sim 6.2 venv is 26 GB against 4 GB for the kitless one.
4. **Isaac Sim 6.2 install needs overrides.** `isaaclab[isaacsim]==3.0.0` does not resolve as published:
   `isaacsim-kernel` pins `urllib3==2.7.0`, `isaaclab` requires `urllib3>=2.8.0`, and `mujoco-usd-converter==0.6.1`
   is only on PyPI while the NVIDIA index also carries the package (uv's index-confusion guard rejects it). Install
   needs `override-dependencies = ["urllib3>=2.8.0"]` and `index-strategy = "unsafe-best-match"`.
5. **rsl_rl.** PyPI: `rsl-rl-lib` 5.5.1 (2026-09-09), 5.5.2 (2026-10-28), 6.0.0 (2026-11-20);
   `rsl-rl-lib-extras` 6.0.0.0–6.0.0.2 (2026-11-24/25, same `rsl_rl` package plus SHAC, equivariant models,
   SuperMimic and a `LearnedDynamics`/`WorldModel` extension for differentiable rollouts; it is *not* an RWM port).
   5.5.1 → 6.0.0 changes that touch us: `PPO.process_env_step()` returns a step dict, `PPO.update()` returns
   `(loss_dict, stats_dict)`, `Logger.process_env_step(dones, extras, step_dict)` and
   `Logger.log(it, start_it, total_it, collect_time, learn_time, loss_dict, stats_dict, ...)`, actor and critic are
   separate `self.actor`/`self.critic` models (`MLPModel`), `RolloutStorage.add_transition()` (singular), new
   `storage/replay_buffer.py`, `runners/off_policy_runner.py`, `algorithms/sac.py`. The runner and algorithm
   constructor signatures, the config keys the runner reads (`actor`, `critic`, `algorithm`, `obs_groups`, `logger`,
   `save_interval`, …) and `OnPolicyRunner.load(path, load_cfg, strict, map_location)` are identical in 5.5.1 and
   6.0.0, which is why Isaac Lab 3.0.0's wrapper works unmodified. `algorithm.class_name` is resolved with
   `rsl_rl.utils.resolve_callable`, which accepts `"package.module:Class"`, so a custom algorithm plugs into the
   stock runner without forking. `Symmetry` has `use_mirror_loss` / `mirror_loss_coeff` (agent-5's G1 fix is a
   config flag).
6. **Isaac Lab `main`** (467b345, 2026-12-02): `rsl-rl-lib-extras==6.0.0.2`, Newton at git SHA d31603f
   (1.9.0.dev0), `ovphysx==0.8.1`, `isaacsim==6.2.0.0`. Its `isaaclab_rl` was reorganized after 3.0.0
   (`entrypoints/backends/runner_rsl_rl.py`, SAC, SuperMimic configs); its `create_rsl_rl_runner` resolves
   `agent_cfg.class_name` by name, 3.0.0's hard-codes `OnPolicyRunner`/`DistillationRunner`. With the extras wheel
   installed, 3.0.0's `check_rsl_rl_version()` fails (`importlib.metadata.version("rsl-rl-lib")`), so on 3.0.0 the
   override must be `rsl-rl-lib`, not `-extras`.
7. **Newton.** PyPI has 1.7.0 and 1.8.0 (2026-11-11); Isaac Lab 3.0.0 pins 1.6.1. Issue newton#5517 (MPM proxy
   feedback scales by 1/substeps) is still open; your PR #5622 (fix) and #5766 (MuJoCo force-space contact damping
   ratio) are open. `/home/andreg/Repos/newton` is on `fix/mujoco-force-space-limit-damping-ratio` (f34dd4cf), fork
   `AndruGomes13/newton`.
8. **Upstream RWM has not moved.** `leggedrobotics/robotic_world_model` master is 82147f9 (2026-10-29, badge change
   only; three closed/open PRs from phantuanlink: Go2 config, Go2 safety, uncertainty visualization) and
   `leggedrobotics/rsl_rl_rwm` main is 18eebcd (2026-01-10), exactly the commits the fork vendored. No rsl_rl 5/6 or
   Isaac Lab 3 port exists upstream.
9. **Other Isaac Lab 3 facts used below:** `ActuatorNetLSTM.compute` clips with `_clip_effort(effort, joint_vel)`
   (torque-speed curve, PR #28's fix is upstream); `WrenchComposer.add_forces_and_torques_index(forces, torques,
   positions, is_global)` applies forces at the body CoM unless `positions` are given (global, or body-frame offsets
   from the CoM) and derives the moment itself; `PhysxRigidBodyMaterialCfg` has `compliant_contact_stiffness`,
   `compliant_contact_damping`, `friction_combine_mode`; `NewtonMaterialCfg` has per-material `contact_stiffness`,
   `contact_damping`, `contact_friction_gain`; `isaaclab_newton` ships `NewtonMPMManager`, `MPMSolverCfg`, MPM
   spawners (`sim/spawners/mpm`) and examples (`examples/mpm/g1_coupling.py`); `isaaclab_assets` has `G1_29DOF_CFG`
   (Nucleus USD); actuator delay configs exist (`actuator_pd_cfg.py`); `MeshPitTerrainCfg` exists.

### 1.1 Isaac Sim 6.2 render check

Isaac Sim 6.2.0.0 (the version Isaac Lab 3.0.0 pins) does not crash on render with driver 595.99.02: the `--video`
run above went through the headless Kit visualizer and the RTX renderer and wrote a valid clip
(`[VideoRecorder] Wrote 50 frames`). Physics-only headless also runs. So the driver problem was specific to Isaac
Sim 5.1. It changes nothing in the recommendation: the kitless stack is enough and 22 GB smaller.

### 1.2 Version recommendation

**(a) Isaac Lab 3.0.0 with `rsl-rl-lib==6.0.0` overridden.** Verified above with no patching: the wrapper, config
classes and `OnPolicyRunner` contract are unchanged between 5.5.1 and 6.0.0. Reasons against (b) Isaac Lab `main`
at a SHA: it moves weekly (Newton 1.9 dev, ovphysx 0.8.1, Isaac Sim 6.2 pins, reorganized `isaaclab_rl`), it has
no release notes, and nothing we need is only on `main`. Revisit when 3.1 is released (it will carry rsl_rl 6 and the
runner-by-name factory).

`pyproject.toml` sketch for step 1:

```toml
dependencies = ["isaaclab[ovphysx]==3.0.0", "rsl-rl-lib==6.0.0", "cyclopts", ...]
[tool.uv]
override-dependencies = [
  "rsl-rl-lib==6.0.0",   # Isaac Lab 3.0.0 pins 5.5.1; its wrapper works with 6.0 (docs/porting.md §1)
  # "newton[sim] @ git+https://github.com/AndruGomes13/newton@<sha>",  # swap the 1.6.1 pin for a fork commit
]
# [tool.uv.sources]
# newton = { path = "/home/andreg/Repos/newton", editable = true }  # or a local clone
```

Isaac Sim is not a dependency: ovphysx trains, OVRTX records video. Keep the `isaacsim` extra out unless a Kit-only
tool (USD import of a new robot, the Kit viewport) is needed, and then install it in a separate venv with the
overrides of §1.4.

## 2. Feature table

Decision legend: **port** (same design, rewritten on the new stack), **merge** (folded into another row),
**redesign**, **drop**, **defer**.

### 2.1 Authors' RWM / RWM-U (upstream `rsl_rl_rwm` 18eebcd and `robotic_world_model` 82147f9)

The authors' additions over `rsl_rl` 3.1.0, by file: `algorithms/mbpo_ppo.py` (580 lines), `modules/system_dynamics.py`
(349), `modules/architectures/{mlp,rnn}.py` (232), `runners/mbpo_on_policy_runner.py` (469), `storage/replay_buffer.py`
(110), `modules/plotter.py` (119), a `valid_env_mask` in `storage/rollout_storage.py` (imagination envs that already
terminated are excluded from the PPO batch), `wandb_utils.add_figure`, and the `__init__` exports. Everything else in
`rsl_rl_rwm/` equals `rsl_rl` 3.1.0.

| Feature | Source | Decision | Reason |
|---|---|---|---|
| MBPO-PPO (`MBPOPPO(PPO)`: real + imagination storages, combined mini-batches, dynamics training/eval, uncertainty penalty) | `rsl_rl_rwm/rsl_rl/algorithms/mbpo_ppo.py` | port into `rwm/algorithms/mbpo_ppo.py` | Core of the thesis. Subclass rsl_rl 6 `PPO`; keep method bodies as upstream text; the boundary changes are `update()` → `(loss_dict, stats_dict)`, `process_env_step()` → step dict, `self.policy` → `self.actor`/`self.critic`, `add_transitions` → `add_transition`. |
| `SystemDynamicsEnsemble` + MLP/RNN architectures (state/extension/contact/termination heads, ensemble, bound loss) | `modules/system_dynamics.py`, `modules/architectures/` | port verbatim into `rwm/modules/` | Pure torch, no rsl_rl coupling. |
| `MBPOOnPolicyRunner` (collect real + imagination, pretrain/finetune schedule, dynamics warm-up, logging of imagination episodes) | `runners/mbpo_on_policy_runner.py` | port into `rwm/runners/mbpo_on_policy_runner.py`, adapted | Subclass rsl_rl 6 `OnPolicyRunner`; `learn()` is rewritten around the new `Logger` (`process_env_step` step dict, `log(loss_dict, stats_dict)`); `imagine()`, `save()`, `load()` stay close to upstream. |
| RWM `ReplayBuffer` (per-env sequences with reset-aware index generation for the dynamics model) | `storage/replay_buffer.py` | port into `rwm/storage/replay_buffer.py` | rsl_rl 6's new `ReplayBuffer` (for SAC) has `sample_sequence` but different reset/ordering semantics; keeping the authors' buffer keeps the dynamics-training loop identical. Deviation recorded in `rwm/UPSTREAM.md`. |
| `valid_env_mask` in `RolloutStorage` | `storage/rollout_storage.py` diff vs 3.1.0 | port as `rwm/storage/rollout_storage.py` (subclass of rsl_rl 6 `RolloutStorage`, masked `generator`/`mini_batch_generator`) | Needed for imagination termination; rsl_rl 6 has no mask. Small. |
| `Plotter` (PCA, trajectory figures) + wandb `add_figure` | `modules/plotter.py`, `utils/wandb_utils.py` | defer | Diagnostics only; rsl_rl 6's `Logger` owns the writer. Add a matplotlib helper when the step-2 loss curve needs it. |
| Imagination env, online (`ManagerBasedMBRLEnv`, `AnymalDManagerBasedMBRLEnv`: state parsing, imagination rewards, command/interval resampling in imagination) | `source/mbrl/mbrl/mbrl/envs/manager_based_mbrl_env.py`, `.../config/anymal_d/envs/anymal_d_manager_based_mbrl_env.py` | redesign: one `rwm/imagination_env.py` | The offline trainer re-implements the same reward terms, state layout and command logic (`scripts/.../model_based/envs/{base,anymal_d_flat}.py`, 494 lines). One imagination env, constructed either from a live `ManagerBasedRLEnv` (online) or from a dataset of initial states (offline), removes the duplicate. Reward terms come from the task's reward config, not a hand-written copy. |
| Imagination env, offline + offline trainer (`PolicyTraining`, `ModelBasedExperiment`, dataclass configs, `utils/math.py`) | `scripts/reinforcement_learning/model_based/` (3 364 lines) | merge into the row above + `cli/train.py --offline` | `utils/math.py` (2 002 lines) is a copy of `isaaclab.utils.math`: drop. `PolicyTraining.learn` is `OnPolicyRunner.learn` without a simulator: run the MBPO runner with zero real envs instead. The dataclass config tree becomes the same `RslRl*Cfg` classes the online run uses. |
| Pretrain / Finetune / Visualize task variants and `system_*` observation groups (`SystemStateCfg`, `SystemActionCfg`, `SystemExtensionCfg`, `SystemContactCfg`, `SystemTerminationCfg`) | `.../config/anymal_d/flat_env_cfg.py`, `agents/rsl_rl_ppo_cfg.py`, `mbrl/rl/rsl_rl/rl_cfg.py` | port as task variants in `tasks/anymal_d.py` + `rwm/cfg.py` | The observation groups are the dynamics-model interface; keep names. `Init` variant (plain PPO) becomes the stock flat task. |
| `ManagerBasedVisualizeEnv` + `visualize.py` (imagination rollouts rendered next to the real robot) | `mbrl/envs/manager_based_visualize_env.py`, `scripts/.../rsl_rl/visualize.py` | defer | Useful figure for the thesis, not needed for any acceptance check; needs the Kit or OVRTX viewer design first. |
| Authors' pretrained ensemble and dataset (`assets/models/pretrain_rnn_ens.pt`, `assets/data/state_action_data_0.csv`) | `assets/` | drop | Trained on Isaac Lab 2.2 state layout; no backward compatibility required. Step 2 regenerates both (pretraining run, recorded initial states). |
| Velocity/pose command terms, visualize events, `body_contact` observation | `mbrl/envs/mdp/` | merge into `tasks/mdp.py` | Keep only what the imagination env uses (command resampling with interval, contact observation). |
| Author bug: `joint_acc = (joint_vel - last_obs["policy"][:, 12:24]) / dt` (slice 12:24 is `joint_pos_rel`, so the "acceleration" is velocity minus position) | `anymal_d_manager_based_mbrl_env.py:112`, `model_based/envs/anymal_d_flat.py:122` | fix, record as deviation | With one imagination env the fix is one line: keep the previous imagined `joint_vel`. The `dof_acc_l2` reward weight is small (−2.5e-7), so the effect on the RWM-U result is expected to be small; measure in step 2 (train both ways once). |

### 2.2 My changes to the training stack

| Feature | Source | Decision | Reason |
|---|---|---|---|
| `imagination_infos` initialized outside the imagination branch (crash during pretraining) | 601bbfa (ground-compliance line), master `rsl_rl_rwm/.../mbpo_on_policy_runner.py:71` | port | Real bug (`logs/runs/pretrain_crashed_imagination_infos.log`). |
| `--seed`, `--max_iterations`, `--uncertainty_penalty_weight` overrides for the offline trainer | #20 (merged), #15 (open) | merge into `cli/train.py` | Hydra-style `key=value` overrides already exist in Isaac Lab 3's `resolve_task_config`; the CLI exposes seed/iterations/penalty as cyclopts options. |
| `evaluate.py`: headless multi-policy eval (return, fall rate, episode length, tracking errors, per-term rewards; 1024 envs × 2 episodes, seed 42) | #15 (open), `scripts/.../rsl_rl/evaluate.py` | port as `cli/eval.py` | This protocol produced every RWM-U, ground-compliance and sand-proxy table; it is the step-1/2 acceptance tool. Loads rsl_rl 6 checkpoints by `params/agent.yaml` (what `mbrl.rl.rsl_rl.load_policy` on `rma` did). |
| uv project, Python 3.11, cu128 torch index, constraint block | #13/#19 | drop | Replaced by python-starter + Isaac Lab 3 pins (§1.2). |
| Vendored `rsl_rl_rwm` subtree + editable install | #14 | drop | Upstream `rsl-rl-lib` as a dependency; RWM code lives in `rwm/`. |
| `policy_io` (manifest + TorchScript + golden replay) and `scripts/policy/export_policy.py` | #16, agent-5 additions (residual policy, asymmetric critic export) | drop | Existed only to cross the 2.3 → 3 gap. One stack loads `model_*.pt` + `params/agent.yaml` directly through rsl_rl 6; Isaac Lab 3's `isaaclab_rl.rsl_rl.exporter` already does ONNX/JIT export when a deployment file is wanted. The manifest's useful part (observation term list, joint order, action scale) is the task config itself. |
| `eval_newton/` separate uv project (Python 3.12, torch 2.11) | #17 | drop | Its contents move into the package (sand, strip, metrics) and run under `physics=newton_mjwarp`. |
| Worktree helper (`scripts/worktree.sh`, shared `logs/`) + README sections | #18 (open) | drop | Plain `git worktree`; no shared `logs/` by design (each worktree gets its own). |
| ruff pre-commit switch | #22 | drop | python-starter config instead. |
| `TorqueSpeedActuatorNetLSTM` (torque-speed clamp for the LSTM net) + Newton actuator replay tests | #28 (`mbrl/actuators.py`, `tests/test_actuator_vs_newton_sim.py`, `newton_actuator_replay.py`) | drop | Fixed upstream: Isaac Lab 3 `ActuatorNetLSTM.compute` passes `joint_vel` to `_clip_effort`. On one stack both backends run the same actuator class, so the cross-venv replay test has nothing to compare. |

### 2.3 Ground compliance and RMA

| Feature | Source | Decision | Reason |
|---|---|---|---|
| `CompliantPatchTerrainImporter` (grid of PhysX boxes with per-patch compliant stiffness/damping) + `Ground-{Hard,Soft,DR}` tasks | #12, `.../anymal_d_ground/` | redesign | Isaac Lab 3 exposes compliance per material on both backends (`PhysxRigidBodyMaterialCfg.compliant_contact_*`, `NewtonMaterialCfg.contact_stiffness/damping`). One `terrain/tiles.py` spawns tiles with a material per stiffness level and a backend-specific material fragment; the `Ground-*` tasks become stiffness-range options of the benchmark Compliant task (#25 already merged them that way). 4× PhysX slowdown with compliant tiles (agent-5) stays a known cost. |
| Transfer matrix + plots + seed aggregation (`scripts/ground/transfer_matrix.py`, `plot_transfer.py`) | `agent-2`, `rma` branch | port the sweep as `cli/eval.py --sweep stiffness=...`; plots defer | Same eval protocol as `evaluate.py` over a list of floors. Results to reproduce (3 seeds, it 999, `logs/ground_transfer/summary_hard_soft_dr_drasym_rma_it999`): fall rate at 2.5 kN/m hard 0.82, soft 0.27, DR 0.24, RMA 0.24; on rigid all ≤ 0.016. |
| Fall analysis / render (`record_falls.py`, `analyse_falls.py`, `render_falls.py`) | `rma` branch, `logs/ground_falls/` | defer | One-off diagnostics (knee hits floor first in 85-97 % of soft-floor falls). |
| RMA: `RMAActorCritic` (env-factor encoder), `AdaptationModule` (1-D CNN over 50-step history), `RMAStudentTeacher`, `RMAAdaptation(Distillation)`, `RslRlRma*Cfg`, `anymal_d_ground_rma` tasks (`env_factors`, `history` obs groups), `DR-Asym` baseline, simulator-free tests | #7 (merged core), #10 (open: pipeline + scripts + README), `rsl_rl_rwm/rsl_rl/modules/rma.py`, `algorithms/rma_adaptation.py`, `tests/test_rma.py` | port into `rma/` on rsl_rl 6 | Baseline for the thesis comparison. rsl_rl 6 models are `MLPModel` per actor/critic; the encoder becomes an actor model class (`models/rma.py`), phase 2 a `Distillation` subclass. Keep the toy-env tests (they catch shape/order bugs). Known result to keep in mind: RMA's gain is mostly the privileged critic; adaptation lag 0.55 s. |
| `--checkpoint` as an explicit file for fine-tuning, asymmetric-critic policy loading | agent-5 `train.py` diff, `mbrl/rl/rsl_rl/policy_loading.py` | merge into `cli/train.py` / `cli/eval.py` | Small conveniences every later experiment used. |

### 2.4 Benchmark, Newton eval, sim-to-sim

| Feature | Source | Decision | Reason |
|---|---|---|---|
| `Bench-{Flat,Compliant,Rough,Mixed}` ANYmal-D tasks (shared 48-dim blind obs, `system_*` groups, rough-task rewards + `stand_still`, one PPO config, 1500 it) + `MixedTerrainImporter` (compliant columns in the rough curriculum) | #25 (`anymal_d_bench/`) | port as `tasks/anymal_d.py` variants | The fixed envs every method trains on. Mixed's "placeholder sub-terrain + separate box per tile" trick is needed because the generator merges tiles into one mesh; keep it. The reward TODO (crouched skating gait, `docs/plans/sim2sim-solver-sensitivity.md`) is a follow-up, not a port item. |
| `Bench-Sand` + 1 m sand pits in Mixed + shank RFT + `base_near_surface` termination | `benchmark-rft-wip` (cbc4a05) | merge into the sand step (§2.5) | Unmerged WIP with a known bug (sand only acts in each env's spawn tile). Its ideas (pit depth by terrain level, looseness curriculum) return with the merged sand action term. |
| MPM sand (`SandCfg`, `add_sand` proxy coupler, `kinematic_box_cfg`, `reset_sand_solver`, `sand_diverged`, module constants) | #8, #23, #26 (`eval_newton/src/eval_newton/sand.py`) | port as `sand/mpm.py` | Evaluation-only Newton sand. `reset_sand_solver` keeps `flags=StateFlags.PARTICLE` (#26: without it the coupled MuJoCo state reset zeroed the joints). `substeps=1` because of newton#5517 stays until the fork fix is in the pinned Newton. Uses the private `_generate_grid_particles` (pinned `isaaclab==3.0.0`). |
| Strip pit (`StripLayout`, ramps, `add_strip`, `strip_sand_cfg`) | #23 (`strip/layout.py`, `scene.py`) | port as `terrain/strip.py` | Backend-agnostic boxes; with sand on Newton, rigid/empty pit on both. |
| Strip-crossing eval (`StripVelocityCommand`, `CrossingTracker`: crossed/fell/veered/stuck/diverged, pit progress, CoT; `eval_strip.py` cyclopts CLI; `--spawn_gap`, `--crossed_margin`, `--ground {flat,pit,sand}`, G1 support) | #11, agent-5/6 uncommitted `eval_newton/scripts/` additions | port as `cli/eval.py strip` | The main sand metric. The task is built from the training task config (`build_env_cfg` on `Isaac-Velocity-Flat-AnymalD` today → on our own task), so joint-order remapping disappears. |
| Eval suite (versioned condition set, resume, `summary.json`) | #25 (`eval_suite.py`) | port | Small; keep `SUITE_VERSION`. |
| Sim-to-sim PhysX vs Newton on Bench-Mixed (`terrain.npz` hand-off, compliant tile matching through MuJoCo force-space mode, `kd × 1/sqrt(1−d)` damping correction, friction set to 0.6 on both) | #27 (open) | redesign | On one stack the check is the same script run twice with `physics=ovphysx` and `physics=newton_mjwarp`: no terrain export (same generator, same seed; assert the meshes match once), no joint-order remap, same actuator. What remains physical: (1) compliant tiles map to `NewtonMaterialCfg.contact_stiffness/damping`; (2) the `1/sqrt(1−d)` damping correction is what your Newton PR #5766 fixes at the source, so apply it only while the pinned Newton lacks the fix (one flagged line); (3) friction combine: set `friction_combine_mode="max"` on the PhysX materials with one coefficient per body (PhysX default multiply vs MuJoCo max is otherwise a hidden 0.6 vs 1.0 difference). Known noise floor from the old run: PhysX-vs-Newton gap ≈ PhysX 4/0-vs-16/4 solver-iteration gap. |
| `eval_newton.deploy` (policy-specific actuator/joint-order config shared by the Newton evals) | #27 | drop | Only needed across versions. |

### 2.5 Sand on PhysX (3D-RFT) and the sand-adaptation experiments

| Feature | Source | Decision | Reason |
|---|---|---|---|
| 3D-RFT (`rft3d.py`: generic stress fits, media scaling, leading-edge rule, box/sphere surface grids, `v_eps` static support) | #9 (`mbrl/sand/rft3d.py`), agent-6 extension (`g1_gm_loco/rft3d.py`: spacing-based grids, exposed coefficients, corrected `c3^16`, plastic rising-element rule) | port, merged: one `sand/rft3d.py` from agent-6's version + master's sphere grid and tests | Two copies drifted (168 diff lines); agent-6's is the reviewed one (coefficient typo fix, plasticity). Keep `test_rft3d.py` (published sanity values, symmetry). |
| `RFTSandAction` (action term applying the sand wrench per substep via the instantaneous wrench composer), `SandBed` with per-env depth/material resampling, `reset_root_on_sand` | #9 (`mbrl/sand/rft_sand.py`), agent-6 `RFTSandJointPositionAction` (G1 ankle boxes, material DR, wrench scale, depth curriculum), agent-3/5 `SandJointPositionAction` (ANYmal feet/shank/thigh spheres, `UniformSandLayer`/`PitSandLayout`, strip-crossing episodes) | redesign: one `sand/rft_action.py` | Three action terms do the same thing with different collider lists and layouts. One term: list of `(body, collider)` pairs, a `SandBed` (depth field: uniform or from pit tiles), material DR. Use `positions=` on the composer so it computes moments itself (the "wrench at CoM vs link origin" gap of §3). The analytic depth×MLP force models of agent-3 (`sand_force.py`) are dropped: the write-up found the fitted model no better than the RFT prior. |
| RFT calibration against Newton MPM (G1 foot experiments, pydantic schema, `fit_rft.py`, `G1_NEWTON_SAND_MU06` preset) | #21 | port as `cli/calibrate.py` + `sand/calibration.py` | On one stack the Newton recording and the PhysX replay are two calls of the same code. Keep the data file and `test_fit_rft.py`. |
| Sand-pit terrain (`SandPitTerrainCfg`, walled pits sunk with terrain level, flush RFT sand), rough-blind tasks, approach/slow-approach command curricula (`SandApproachVelocityCommand`), sand-aware rewards/terminations (`feet_air_time_sand`, `foot_clearance_sand`, `sand_fall`) | agent-3 `anymal_d_sand/` (uncommitted), agent-6 `MeshPitTerrainCfg` use | port, merged into `terrain/` and `tasks/` | These produced the key result (proxy_D 11/12 exits in 15–20 cm sand vs 2/12 for rough-only). Rough-blind becomes the default blind rough task. |
| Sand-adaptation pipeline: record PhysX/Newton trajectories (`record_physx.py`, `record_sand.py`), fine-tune the RWM world model on target-domain data (`wm_train.py`, `wm_common.py`, `wm_eval.py`, `wm_sweep.py`), adapt the policy in imagination (full or residual, `policy_adapt.py`, `residual_policy.py`), export, strip eval; queue scripts | agent-3 `scripts/sand_adapt/` (3 900 lines + two READMEs), `logs/sand_adapt/` | redesign as step 8 (`cli/record.py`, `cli/adapt.py` on top of `rwm/`) | This *is* the thesis pipeline (online adaptation from little target data), so it is kept as a feature, not as these scripts: they duplicate the runner and the imagination env for the offline case, which §2.1 merges. Carry over the findings: 3 s of sand data got the robot across 10 cm sand, the residual policy never learned exits (no exits in the data), imagination survival did not predict Newton outcomes. |
| Proxy strip eval (`proxy_strip_eval.py`), PhysX sanity (`physx_sanity.py`), gait compare, strip tables | agent-3 | merge into `cli/eval.py` | Same strip metric on PhysX; useful because one stack runs the strip on both backends. |

### 2.6 G1, GM-Loco, robust DR

| Feature | Source | Decision | Reason |
|---|---|---|---|
| Unitree G1 29-DoF robot (URDF + meshes under LFS, `robot_cfg.py`), flat velocity task (proprioceptive history, gait clock, phase-contact reward, termination penalty), left-right symmetry map, `Flat-G1-{v0,Play}` | agent-4 (1ff5782) | port as `tasks/g1.py` | Isaac Lab 3 has `G1_29DOF_CFG` (Nucleus USD); try it first and keep the URDF import only if joint names/limits differ. Symmetry goes through rsl_rl 6's `Symmetry` extension (`use_mirror_loss=True`, agent-5's fix for the warm-start asymmetry). |
| AMP (`AMPPPO`, LSGAN discriminator, retargeted LAFAN1/AMASS clips, `prepare_amp_motions.py`, style metrics, `record_walk.py`, `render_walk.py`) | agent-4 (faf3be1, `rsl_rl_rwm/.../amp_ppo.py`) | defer | Human-likeness is outside the adaptation thesis; `rsl-rl-lib-extras` ships SuperMimic for that if it ever returns. |
| Motion-generator reference tracking (`Flat-G1-Gen`, `train_motion_generator.py`, `motion_reference.py`) | agent-4 (uncommitted) | drop | Write-up concludes tracking quality is the bottleneck and the next step (retiming) was never done. |
| GM-Loco 3D-RFT G1 task (ankle box colliders 5×5 per face, material DR with two-material beds, `sand_depth_levels` tracking curriculum, privileged `priv` obs group, sand-aware rewards, `GMLoco-Rough` mixed terrain with `MeshPitTerrainCfg` sand pits, `rough_nosand` control) + `eval_rft.py`, `eval_flat_g1.py`, `eval_terrains_g1.py` | agent-6 (uncommitted, `g1_gm_loco/`, `scripts/gm_loco/`) | port, merged into the sand action term (§2.5) and `tasks/g1.py`; evals into `cli/eval.py` | Best G1 result (gmp1499 34/36 Newton exits; mixed-terrain DR policy removes the flat-ground cost). Warm-start pitfall (fresh Adam at lr 1e-3 destroys the actor; start at 1e-5) becomes a CLI default for fine-tuning. |
| Robust-DR ANYmal-D task (`RobustTerrainImporter`: rough/stairs/boxes/pits/sand tiles/strip pits/sand fields with curriculum; friction/mass/CoM/link-mass DR; `ScaledActuatorNetLSTM` effort scale; actuation delay 0–20 ms; pushes + constant wrench; privileged critic with surface/sand scan, sand state, contact forces, DR params), `Hist`, `NarrowDR`, `Deep`, `NoSand` variants; G1 robust v1–v4 | agent-5 (uncommitted, `anymal_d_robust/`, `g1_robust/`) | port as the DR step, merged with §2.5 terrain and sand term | The decisive finding (broad rough curriculum with 15–20 cm step-ups → 48/52 Newton exits; sand tiles add a small margin) makes this the main training env for both robots. Actuator delay: use Isaac Lab 3's delayed actuator configs instead of a custom class if they cover 0–4 substeps. |
| PhysX terrain benchmark (`eval_terrains.py`: falls/min and tracking per sub-terrain, 2000 envs × 40 s), flat precision benchmark (`eval_flat.py`: fixed commands, power, CoT, standing drift), heading diagnostics (`diag_heading*.py`) | agent-5, agent-6 | port into `cli/eval.py` (`terrains`, `flat`); heading diag merge into `flat` | These tables are how every policy was compared. |
| Queue / post-train shell scripts (`newton_queue.sh`, `post_train*.sh`, `train_queue.sh`, `round4.sh`) | agent-3/5/6 | drop | Session tooling. |

## 3. Known gaps re-checked against Isaac Lab 3

| Gap | Finding | What the port does |
|---|---|---|
| Wrench composer applies forces at the CoM, not the link origin | Confirmed in `isaaclab/utils/wrench_composer.py`: with `positions=None` forces act at the CoM and produce no moment; with `positions` (world points, `is_global=True`) the composer adds `r × F` itself. The old `RFTSandAction` computed its own lever about `body_com_pos_w` (correct); agent-6's `rft_action.py` sums the moment "about the foot link origin" then hands it to the composer, which is a frame mismatch unless the force is also moved. | The merged sand term passes the surface-element positions and per-element forces to `add_forces_and_torques_index(..., positions=, is_global=True)` and no torque of its own. One opt-in sim test: a box with an offset CoM tilts the right way on both backends. |
| PhysX vs Newton friction combine (multiply vs max) | Isaac Lab 3 exposes `friction_combine_mode` on `PhysxRigidBodyMaterialCfg`; MuJoCo-Warp takes the max. | Set `"max"` explicitly on every PhysX material and give each body one coefficient, so both backends see the same number. Assert in the sim2sim script. |
| Compliant contact damping `kd × 1/sqrt(1−d_max)` on Newton | Your Newton PR #5766 ("Fix MuJoCo force-space contact damping ratio") addresses the cause; still open, so the pinned 1.6.1 has the bug. | One line, flagged `# newton#5766`, applied only when `newton.__version__` lacks the fix; removed when the fork pin moves. |
| LSTM actuator torque-speed clamp | Fixed in Isaac Lab 3 (`actuator_net.py:92`). | Nothing to port. |
| `reset_sand_solver` needing `flags=StateFlags.PARTICLE` | Still required on `NewtonMPMManager.reset_solver_state` (3.0.0). | Keep, with the #26 comment. |
| Imagination `joint_acc` from the `joint_pos` slice | Confirmed in both envs (§2.1). | Fix; A/B once in step 2. |
| newton#5517 (MPM proxy feedback ÷ substeps) | Open; fix PR #5622 open. | `substeps=1` stays; the override hook in `pyproject.toml` is how to test the fork. |
| Isaac Sim 5.1 render crash on driver 595 | Not applicable kitless (OVRTX video verified). Isaac Sim 6.2 result in §1.1. | Video via `--viz newton_rtx`. |

## 4. What replaces the two-stack scaffolding

- `policy_io` → nothing: rsl_rl 6 checkpoints plus the task config are the interface; Isaac Lab's exporter for ONNX.
- `eval_newton/` → `sand/mpm.py`, `terrain/strip.py`, `cli/eval.py strip` in the main package, run with
  `physics=newton_mjwarp`.
- Cross-version sim2sim (#27) → the same eval under two `physics=` values; the material-mapping lines are the only
  physics left in it.
- `scripts/worktree.sh`, `uv` constraint block, vendored `rsl_rl_rwm` → python-starter template, upstream
  `rsl-rl-lib`.

## 5. Package layout (flat, decided here)

```
pyproject.toml  uv.lock  .python-version  ruff.toml  ty.toml  .pre-commit-config.yaml
src/oamt/
  tasks/      anymal_d.py  g1.py  mdp.py            gym registrations, task variants, MDP terms
  terrain/    tiles.py  strip.py  importer.py       compliant tiles, strip pit, mixed/sand-pit importer
  sand/       rft3d.py  rft_action.py  mpm.py  calibration.py
  rwm/        UPSTREAM.md  cfg.py  imagination_env.py
              algorithms/mbpo_ppo.py  modules/system_dynamics.py  modules/architectures/{mlp,rnn}.py
              runners/mbpo_on_policy_runner.py  storage/{replay_buffer,rollout_storage}.py   (upstream file names)
  rma/        models.py  adaptation.py  cfg.py
  cli/        train.py  play.py  eval.py  record.py  adapt.py  calibrate.py   (cyclopts; AppLauncher argparse only where launch_simulation needs it)
tests/        rft3d, strip layout, crossing metrics, rma toy env; sim tests behind RUN_SIM_TESTS=1
assets/       robots (only if the Nucleus G1 is unusable), calibration data
docs/         porting.md
```

`rwm/UPSTREAM.md` records the upstream commits (`rsl_rl_rwm` 18eebcd, `robotic_world_model` 82147f9, `rsl_rl` 6.0.0)
and every deliberate deviation with one line each.

## 6. Steps and acceptance checks

1. **Skeleton and baseline.** uv project on Python 3.12, `isaaclab[ovphysx]==3.0.0` + `rsl-rl-lib==6.0.0`
   override, Newton swap hook, python-starter tooling, `cli/train.py`/`play.py`/`eval.py` thin wrappers over
   `isaaclab_rl.entrypoints`. *Accept:* stock `Isaac-Velocity-Flat-AnymalD` PPO, seed 42, 4096 envs, 2000 it,
   headless on ovphysx; report mean reward, `error_vel_xy`, steps/s next to the old repo run with the same seed and
   iterations (old pretrain run 2026-11-19_14-52-21: 80.6k steps/s, mean reward 23.05 over the last 100 it,
   `error_vel_xy` 0.20; that run also trained the dynamics model, so the old plain-PPO number is re-run in step 1).
   Plus one `--video --viz newton_rtx` clip and one `physics=newton_mjwarp` run of the same task.
2. **RWM / RWM-U on rsl_rl 6.** `rwm/` as in §5, pretrain and finetune task variants, offline mode, `evaluate`
   protocol. *Accept:* reproduce `logs/eval/offline_rwmu.json`'s contrast: 2000-it pretraining (dynamics RNN
   ensemble, history 32, forecast 8), then 500 offline iterations × 3 seeds with uncertainty penalty −1 vs 0,
   evaluated on the pretrain task with 1024 envs × 2 episodes, seed 42. Old numbers: fall rate 0.39/0.23/0.72 with
   the penalty vs 0.89/0.89/0.92 without; mean return 10.0/14.1/−12.5 vs −16.1/−13.9/−12.6. Pass = penalty lowers
   the fall rate for every seed. Also a world-model pretraining loss curve (state loss per iteration) comparable to
   the old run's `Loss/system_dynamics_*` tensorboard scalars.
3. **Benchmark envs + Newton eval + ground compliance.** `Bench-*` tasks, compliant tiles via materials, strip,
   MPM sand, strip eval, suite, sim2sim-by-switch. *Accept:* Bench-Mixed policy (1500 it) evaluated on the strip on
   both backends; rigid strip crossed 16/16 on both; Bench-Mixed sim2sim gap (fell, lin, yaw) within the old noise
   floor (0.003, 0.004, 0.023 mean abs over terrain groups); the Ground-{Hard,Soft,DR} transfer sweep reproduces the
   ordering at 2.5 kN/m (hard ≫ soft ≈ DR).
4. **RMA.** `rma/` on rsl_rl 6, phase 1 + phase 2, DR-Asym baseline, toy-env tests. *Accept:* 3 seeds × 1000 it on
   the compliant task; RMA tracking ≤ DR + privileged critic (yaw error 0.070 vs 0.072 old), adaptation module
   explains ≥ 85 % of the latent variance, toy tests pass.
5. **Sand on PhysX.** Merged 3D-RFT term, pit terrain, approach curricula, calibration CLI. *Accept:*
   `test_rft3d`/`test_fit_rft` pass; calibration reproduces `xi` ≈ 3.5e6 N/m³ for the G1 foot on Newton MPM
   (friction 0.6); an ANYmal-D sand-proxy policy (proxy_D recipe) exits the 15 cm Newton strip ≥ 7/8 while the
   rough-only policy of the same budget exits ≤ 4/8.
6. **G1.** Robot, flat task, symmetry/mirror loss, GM-Loco sand and mixed-terrain tasks, G1 strip/flat/terrain
   evals. *Accept:* flat G1 crosses the rigid strip 8/8 with |heading| < 0.1 rad; GM-Loco rough-DR policy exits
   10 cm and 15 cm Newton sand-only tests 4/4 each and matches the flat specialist on the flat benchmark within
   0.03 m/s linear error.
7. **Robust DR.** Robust terrain importer, robot DR (friction, mass, CoM, actuator scale, delay, pushes, wrench),
   privileged critic, ANYmal-D and G1 variants, terrain benchmark. *Accept:* ANYmal-D robust policy ≥ 48/52 exits
   on the Newton standard set (rigid, 10/15/20 cm, friction 0.48) with flat tracking within 0.01 m/s of the flat
   specialist; G1 robust with mirror loss 48/48 on the 2 m pit matrix with 0 veers.
8. **Online adaptation pipeline.** `cli/record.py` (PhysX/Newton trajectories), world-model fine-tuning on the
   recording, imagination adaptation (full or residual actor), eval. *Accept:* from ≤ 30 s of Newton sand data the
   adapted ANYmal-D policy crosses 10 cm sand ≥ 7/8 (old: 8/8 with 25 s) and the data-efficiency sweep (0, 3, 25 s)
   is monotone; the world-model loss on held-out target data drops after fine-tuning.

Order rationale: 3 before 4 because RMA's task is the compliant benchmark; 5 before 6 because the G1 work is the
sand term plus a robot; 7 after 5 and 6 because the robust terrain reuses both; 8 last because it needs 2 and 5.
