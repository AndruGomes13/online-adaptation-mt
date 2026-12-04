# Porting audit: robotic_world_model → online-adaptation-mt

Audit of `AndruGomes13/robotic_world_model` (Isaac Lab 2.3 training + `eval_newton/` Isaac Lab 3 evaluation) for a
rewrite on one Isaac Lab 3 stack. Dated 2026-12-02, scope revised the same day.

**Scope.** Port what is on `master` and on `origin/newton-eval` (the ANYmal-D benchmark, mixed terrain and Newton
eval suite, #25/#28), plus the open sim-to-sim check #27 that belongs to the mixed-terrain benchmark, where Isaac
Lab 3 still needs it. The unmerged experiments (G1 and AMP on `agent-4`, sand adaptation on `agent-3`, robust DR on
`agent-5`, GM-Loco on `agent-6`, the RMA pipeline #10, `benchmark-rft-wip`) are audited in §2.6 for later but are
not planned here.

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
   6.0.0, which is why Isaac Lab 3.0.0's wrapper works unmodified. One thing to know: 3.0.0's model configs still
   carry rsl_rl 5 fields (`stochastic`), and `isaaclab_rl.rsl_rl.handle_deprecated_rsl_rl_cfg` rewrites them for the
   installed version; the train/play entrypoints call it, so anything that builds a runner itself (our eval CLI)
   must call it too. `algorithm.class_name` is resolved with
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

Isaac Sim is not a dependency: ovphysx trains, OVRTX records video. The backend is only a `physics=` setting, so
Isaac Sim PhysX stays one flag away. ovphysx 0.6.x has rough edges around compliant materials:
`isaaclab_ov/cloner/replicate.py` falls back to a full-stage import because native clones lose
acceleration-spring compliance in OVPhysX 0.6.3, and material randomization stores compliant stiffness as negative
restitution. So step 3a starts with one check (a single compliant tile under the robot: penetration, contact force,
startup time, on `ovphysx` and `isaacsim_physx`); if ovphysx is off or much slower, the compliant tasks train on
`isaacsim_physx` and `isaacsim` becomes an optional dependency group with the overrides of §1 item 4. Not before.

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
| Imagination env, online (`ManagerBasedMBRLEnv`, `AnymalDManagerBasedMBRLEnv`: state parsing, hand-written imagination rewards on predicted state tensors, command/interval resampling in imagination) | `source/mbrl/mbrl/mbrl/envs/manager_based_mbrl_env.py`, `.../config/anymal_d/envs/anymal_d_manager_based_mbrl_env.py` | port upstream-shaped: `rwm/envs/manager_based_mbrl_env.py`, `rwm/envs/anymal_d_manager_based_mbrl_env.py`, close to upstream text | Authors' code; file-to-file mapping is what the upstream re-sync needs. The rewards stay hand-written: Isaac Lab reward terms read the simulator, imagination rewards read predicted tensors. |
| Offline trainer (`PolicyTraining`, `ModelBasedExperiment`, offline imagination envs, dataclass configs, `utils/math.py`) | `scripts/reinforcement_learning/model_based/` (3 364 lines) | defer | Not ported in step 2. If offline training is needed later, first show that the MBPO runner with zero real envs works, then decide between that and porting this trainer; record the decision in `rwm/UPSTREAM.md`. `utils/math.py` (2 002 lines) is a copy of `isaaclab.utils.math` and is dropped either way. The RWM-U check of step 2 uses the finetune (online imagination) task. |
| Pretrain / Finetune / Visualize task variants and `system_*` observation groups (`SystemStateCfg`, `SystemActionCfg`, `SystemExtensionCfg`, `SystemContactCfg`, `SystemTerminationCfg`) | `.../config/anymal_d/flat_env_cfg.py`, `agents/rsl_rl_ppo_cfg.py`, `mbrl/rl/rsl_rl/rl_cfg.py` | port as task variants in `tasks/anymal_d/rwm.py` + `rwm/cfg.py` | The observation groups are the dynamics-model interface; keep names. `Init` variant (plain PPO) becomes the stock flat task. |
| `ManagerBasedVisualizeEnv` + `visualize.py` (imagination rollouts rendered next to the real robot) | `mbrl/envs/manager_based_visualize_env.py`, `scripts/.../rsl_rl/visualize.py` | defer | Useful figure for the thesis, not needed for any acceptance check; needs the Kit or OVRTX viewer design first. |
| Authors' pretrained ensemble and dataset (`assets/models/pretrain_rnn_ens.pt`, `assets/data/state_action_data_0.csv`) | `assets/` | drop | Trained on Isaac Lab 2.2 state layout; no backward compatibility required. Step 2 regenerates both (pretraining run, recorded initial states). |
| Velocity/pose command terms, visualize events, `body_contact` observation | `mbrl/envs/mdp/` | merge into `tasks/mdp.py` | Keep only what the imagination env uses (command resampling with interval, contact observation). |
| Author bug: `joint_acc = (joint_vel - last_obs["policy"][:, 12:24]) / dt` (slice 12:24 is `joint_pos_rel`, so the "acceleration" is velocity minus position) | `anymal_d_manager_based_mbrl_env.py:112`, `model_based/envs/anymal_d_flat.py:122` | port with the bug kept, fix in a separate commit | Reproduce step 2's behavioural check with the author's code first, so a failed check is not ambiguous between a porting bug and the fix; then fix (previous imagined `joint_vel`) and A/B once. Both recorded in `rwm/UPSTREAM.md`. |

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
| Transfer matrix + plots + seed aggregation (`scripts/ground/transfer_matrix.py`, `plot_transfer.py`) | `agent-2`, `rma` branch (unmerged) | port only the stiffness sweep as an option of `cli/eval.py`; plots defer | The sweep is the acceptance check for the ground tasks and is a loop over `evaluate.py`'s protocol. Numbers to reproduce (3 seeds, it 999, `logs/ground_transfer/summary_hard_soft_dr_drasym_rma_it999`): fall rate at 2.5 kN/m hard 0.82, soft 0.27, DR 0.24; on rigid all ≤ 0.016. |
| Fall analysis / render (`record_falls.py`, `analyse_falls.py`, `render_falls.py`) | `rma` branch, `logs/ground_falls/` | defer | One-off diagnostics (knee hits floor first in 85-97 % of soft-floor falls). |
| RMA core: `RMAActorCritic` (env-factor encoder), `AdaptationModule` (1-D CNN over 50-step history), `RMAStudentTeacher`, `RMAAdaptation(Distillation)`, `RslRlRma*Cfg`, simulator-free tests | #7 (merged), `rsl_rl_rwm/rsl_rl/modules/rma.py`, `algorithms/rma_adaptation.py`, `tests/test_rma.py` | port into `rma/` on rsl_rl 6 | On master. rsl_rl 6 models are `MLPModel` per actor/critic; the encoder becomes an actor model class, phase 2 a `Distillation` subclass. Keep the toy-env tests (they catch shape/order bugs). |
| RMA pipeline: `anymal_d_ground_rma` tasks (`env_factors`, `history` obs groups), `DR-Asym` baseline, `scripts/rma/`, adaptation-dynamics study | #10 (open), `rma` branch | defer | Unmerged. Its result (RMA's gain is mostly the privileged critic; estimate lag 0.55 s) is in `scripts/rma/README.md` on that branch for when it is picked up. |

### 2.4 Benchmark, Newton eval, sim-to-sim

| Feature | Source | Decision | Reason |
|---|---|---|---|
| `Bench-{Flat,Compliant,Rough,Mixed}` ANYmal-D tasks (shared 48-dim blind obs, `system_*` groups, rough-task rewards + `stand_still`, one PPO config, 1500 it) + `MixedTerrainImporter` (compliant columns in the rough curriculum) | #25 (`anymal_d_bench/`) | port as `tasks/anymal_d/bench.py` variants | The fixed envs every method trains on. Mixed's "placeholder sub-terrain + separate box per tile" trick is needed because the generator merges tiles into one mesh; keep it. The reward TODO (crouched skating gait, `docs/plans/sim2sim-solver-sensitivity.md`) is a follow-up, not a port item. |
| `Bench-Sand` + 1 m sand pits in Mixed + shank RFT + `base_near_surface` termination | `benchmark-rft-wip` (cbc4a05) | defer | Unmerged WIP with a known bug (sand only acts in each env's spawn tile). |
| MPM sand (`SandCfg`, `add_sand` proxy coupler, `kinematic_box_cfg`, `reset_sand_solver`, `sand_diverged`, module constants) | #8, #23, #26 (`eval_newton/src/eval_newton/sand.py`) | port as `sand/mpm.py`, on the built-in support | `sand.py` already builds on Isaac Lab 3's `NewtonMPMManager`, `MPMSolverCfg` and the MPM grid/points spawners. What the built-ins lack and the module adds: the particle mask under the strip ramps (explicit `MPMPointsCfg` from the grid lattice, which is why it imports the private `_generate_grid_particles`), kinematic walls with the particle contact margin, `reset_solver_state(flags=StateFlags.PARTICLE)` (#26: without it the coupled MuJoCo reset zeroed the joints), the per-env divergence check, and the tuned solver constants (`substeps=1` for newton#5517, relaxed proxies, 5 coupling passes). In 3b, check whether the lattice can be built from public spawner API; if so drop the private import. |
| Strip pit (`StripLayout`, ramps, `add_strip`, `strip_sand_cfg`) | #23 (`strip/layout.py`, `scene.py`) | ported as `strip/layout.py`, `strip/scene.py`; the pit's grounds as `grounds/` | Backend-agnostic boxes. The pit is a `grounds.Patch` (`StripLayout.pit`), dug in or standing on the runways (`elevated`), and each ground is a `GroundCfg` that fills a patch of any env with whatever floor and walls it needs: rigid/empty, MPM sand (`MPMSandCfg.block` replaces `strip_sand_cfg`), gravel, balance boards, seesaw, snow, mud, foam, ice, water. |
| Strip-crossing eval (`StripVelocityCommand`, `CrossingTracker`: crossed/fell/veered/stuck/diverged, pit progress, CoT; `eval_strip.py` cyclopts CLI; `--spawn_gap`, `--crossed_margin`, `--ground {flat,pit,sand}` (now every ground of `strip/scene.py`), G1 support) | #11, agent-5/6 uncommitted `eval_newton/scripts/` additions | port as `cli/eval.py strip` | The main sand metric. The task is built from the training task config (`build_env_cfg` on `Isaac-Velocity-Flat-AnymalD` today → on our own task), so joint-order remapping disappears. |
| Eval suite (versioned condition set, resume, `summary.json`) | #25 (`eval_suite.py`) | port | Small; keep `SUITE_VERSION`. |
| Sim-to-sim PhysX vs Newton on Bench-Mixed (`terrain.npz` hand-off, compliant tile matching through MuJoCo force-space mode, `kd × 1/sqrt(1−d)` damping correction, friction set to 0.6 on both) | #27 (open) | redesign | On one stack the check is the same eval run twice with `physics=ovphysx` and `physics=newton_mjwarp`: no terrain export (same generator, same seed; assert the meshes match once), no joint-order remap, same actuator. What remains physical: (1) compliant tiles map to `NewtonMaterialCfg.contact_stiffness/damping`; (2) the `1/sqrt(1−d)` damping correction behind a named constant `NEWTON_5766_FIXED = False` (`# newton#5766`) flipped by hand when the pin moves, since a fork commit reports the same `newton.__version__`; (3) friction combine: set `friction_combine_mode="max"` on the PhysX materials with one coefficient per body (PhysX default multiply vs MuJoCo max is otherwise a hidden 0.6 vs 1.0 difference). Old result to keep in mind: compliant tiles track about 2× worse in Newton; that is a physics gap, not a porting target. |
| `eval_newton.deploy` (policy-specific actuator/joint-order config shared by the Newton evals) | #27 | drop | Only needed across versions. |

### 2.5 Sand on PhysX (3D-RFT), master only

| Feature | Source | Decision | Reason |
|---|---|---|---|
| 3D-RFT (`rft3d.py`: generic stress fits, media scaling, leading-edge rule, box/sphere surface grids, `v_eps` static support) + `test_rft3d.py` | #9 (`mbrl/sand/rft3d.py`) | port as `sand/rft3d.py` | Pure torch. Note for later: agent-6's copy (`g1_gm_loco/rft3d.py`) fixes the `c3^16` coefficient typo and adds plasticity; fold those two changes in when that branch is picked up. |
| `RFTSandAction` (action term applying the sand wrench per substep via the instantaneous wrench composer), `SandBed` with per-env depth/material resampling, `reset_root_on_sand`, `sand_term` | #9 (`mbrl/sand/rft_sand.py`) | port as `sand/rft_action.py`, lever computed by hand as upstream | Keep the lever about `body_com_pos_w`. The composer's `positions=` path is only adopted if the offset-CoM sim test (`test_rft_sand_sim.py`, written first) passes against it on Isaac Lab 3; on 2.3 that path took the lever from the link origin, which was measured wrong (§3). |
| RFT calibration against Newton MPM (G1 foot experiments, pydantic schema, `fit_rft.py`, `G1_NEWTON_SAND_MU06` preset, `test_fit_rft.py`) | #21 | port as `cli/calibrate.py` + `sand/calibration.py` | On one stack the Newton recording and the PhysX replay are two calls of the same code with `physics=`. Keep the data file. The G1 foot box is just a box here, no G1 robot needed. |

### 2.6 Unmerged experiments, audited for later (not planned)

These stay on their branches. What to know when they are picked up, so the port of master does not close doors:

| Feature | Source | Note for later |
|---|---|---|
| Sand-adaptation pipeline (record PhysX/Newton trajectories, fine-tune the world model on target data, adapt the policy in imagination, full or residual; `anymal_d_sand/` proxy tasks with pit terrain and approach curricula; rough-blind tasks) | agent-3 (uncommitted), `docs/sand_adaptation/RESULTS.md` | Reuses the RWM runner and imagination env of §2.1, so the one-imagination-env design there is what makes this cheap later. Findings: 3 s of sand data crossed 10 cm sand, the residual never learned exits, imagination survival did not predict Newton; rough-terrain training explained most of the DR failure. |
| G1 29-DoF robot, flat task, symmetry, AMP, motion generator | agent-4 (1ff5782, faf3be1, uncommitted) | Isaac Lab 3 has `G1_29DOF_CFG`; rsl_rl 6 `Symmetry` has `use_mirror_loss` (agent-5's warm-start fix is a config flag). AMP needs an rsl_rl extension; `rsl-rl-lib-extras` carries SuperMimic as an alternative. |
| Robust-DR tasks (broad terrain importer with sand tiles, robot DR incl. actuator scale and delay, privileged critic), terrain and flat benchmarks, heading diagnostics | agent-5 (uncommitted), `docs/robust_dr/RESULTS.md` | Builds on agent-3's sand layer. Isaac Lab 3 has delayed actuator configs. Finding: broad rough curriculum with 15–20 cm step-ups was decisive (48/52 Newton exits). |
| GM-Loco 3D-RFT G1 task (ankle boxes, material DR, depth curriculum, mixed terrain with `MeshPitTerrainCfg` sand pits) + G1 evals | agent-6 (uncommitted), `docs/gm_loco/RESULTS.md` | Its `rft3d.py` and `rft_action.py` should merge into §2.5's modules (coefficient fix, plasticity, box colliders per body). Finding: 34/36 Newton exits; mixing rigid terrain removes the flat-ground cost. |
| RMA pipeline, transfer scripts | #10, `rma` | See §2.3. |
| `Bench-Sand`, sand pits in Mixed | `benchmark-rft-wip` | See §2.4. |
| Queue / post-train shell scripts | agent-3/5/6 | Session tooling, not for the repo. |

## 3. Known gaps re-checked against Isaac Lab 3

| Gap | Finding | What the port does |
|---|---|---|
| Wrench composer applies forces at the CoM, not the link origin | `isaaclab/utils/wrench_composer.py` docstring: with `positions=None` forces act at the CoM with no moment; with `positions` (world points, `is_global=True`, or body-frame offsets from the CoM) the composer adds `r × F` itself. On 2.3 the `positions=` path used the link origin, which was measured wrong for an offset CoM. Not re-measured on 3.0.0 yet. | Keep the hand-computed lever about `body_com_pos_w`. Write the offset-CoM sim test first (a box whose CoM is offset tilts the right way, both backends), run it against the composer path, and switch only if it passes. |
| PhysX vs Newton friction combine (multiply vs max) | Isaac Lab 3 exposes `friction_combine_mode` on `PhysxRigidBodyMaterialCfg`; MuJoCo-Warp takes the max. | Set `"max"` explicitly on every PhysX material and give each body one coefficient, so both backends see the same number. Assert in the sim2sim script. |
| Compliant contact damping `kd × 1/sqrt(1−d_max)` on Newton | Your Newton PR #5766 ("Fix MuJoCo force-space contact damping ratio") addresses the cause; still open, so the pinned 1.6.1 has the bug. | One line behind `NEWTON_5766_FIXED = False` (`# newton#5766`), flipped by hand when the pin moves; a fork commit reports the same `newton.__version__`, so no version detection. |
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
  tasks/      anymal_d/  mdp.py                     gym registrations, task variants (common, rwm, bench, rma), MDP terms
  terrain/    tiles.py  strip.py  mixed.py          compliant tiles, strip pit, mixed importer
  sand/       rft3d.py  rft_action.py  mpm.py  calibration.py
  rwm/        UPSTREAM.md  cfg.py
              envs/manager_based_mbrl_env.py  envs/anymal_d_manager_based_mbrl_env.py
              algorithms/mbpo_ppo.py  modules/system_dynamics.py  modules/architectures/{mlp,rnn}.py
              runners/mbpo_on_policy_runner.py  storage/{replay_buffer,rollout_storage}.py   (upstream file names)
  rma/        models.py  adaptation.py  cfg.py
  cli/        train.py  play.py  eval.py  calibrate.py   (cyclopts; AppLauncher argparse only where launch_simulation needs it)
tests/        rft3d, fit_rft, strip layout, crossing metrics, rma toy env; sim tests behind RUN_SIM_TESTS=1
assets/       calibration data
docs/         porting.md
```

`rwm/UPSTREAM.md` records the upstream commits (`rsl_rl_rwm` 18eebcd, `robotic_world_model` 82147f9, `rsl_rl` 6.0.0)
and every deliberate deviation with one line each.

## 6. Steps and acceptance checks

Acceptance philosophy (every step): matching old numbers is not a goal. The old results carry known bugs (sand
reset, LSTM clamp, the `joint_acc` quirk), so they are a sanity reference, not ground truth. A step is accepted when
the feature works and behaves plausibly, with checks that would catch a porting bug; old numbers are a ballpark,
at most one run per arm. GPU runs are queued one at a time.

1. **Skeleton and baseline.** uv project on Python 3.12, `isaaclab[ovphysx]==3.0.0` + `rsl-rl-lib==6.0.0`
   override, Newton swap hook, python-starter tooling, `cli/train.py`/`play.py`/`eval.py` thin wrappers over
   `isaaclab_rl.entrypoints`. *Accept:* stock flat ANYmal-D PPO learns to walk on ovphysx (seed 42, 4096 envs,
   2000 it); reward, `error_vel_xy` and steps/s in the old ballpark (old pretrain run 2026-11-19_14-52-21: 80.6k
   steps/s, mean reward 23.05, `error_vel_xy` 0.20; that run also trained the dynamics model). One
   `--video --viz newton_rtx` clip and one `physics=newton_mjwarp` run of the same task.
2. **RWM / RWM-U on rsl_rl 6.** `rwm/` as in §5 with upstream file names, pretrain and finetune task variants,
   `evaluate` protocol, `UPSTREAM.md`. *Accept:* the world-model loss decreases to a level similar to the old run
   (`Loss/system_dynamics_*`), and in the finetune task the uncertainty penalty lowers imagination-trained falls vs
   no penalty, 1 seed per arm, evaluated with 1024 envs × 2 episodes. Old 3-seed offline numbers are reference
   only: fall rate 0.39/0.23/0.72 with the penalty vs 0.89/0.89/0.92 without. Done with the author's `joint_acc`
   kept; then the fix in its own commit, A/B once.
3. **Benchmark, Newton eval, sim-to-sim**, three PRs:
   - **3a** benchmark tasks (`Bench-{Flat,Compliant,Rough,Mixed}`, mixed-terrain importer) and compliant tiles via
     per-backend materials, starting with the ovphysx-vs-isaacsim_physx compliance check of §1.2. *Accept:* each
     task trains without error; a hard-ground policy falls more on soft ground than a DR policy (one seed each).
   - **3b** strip pit, MPM sand, strip-crossing eval, eval suite. *Accept:* the strip runs with `flat`, `pit` and
     `sand` ground; a flat policy crosses the rigid strip and falls or stalls in sand; no MPM divergence on a
     default crossing.
   - **3c** sim2sim as the same eval under two `physics=` values. *Accept:* rigid tiles match between backends
     (fell, lin, yaw within the old rigid-group gaps); compliant tiles not worse than the old ≈2× tracking gap.
     Closing that gap is research, out of scope.
4. **RMA core.** `rma/` on rsl_rl 6 (encoder actor, adaptation module, distillation phase), toy-env tests kept.
   *Accept:* `test_rma` passes; phases 1 and 2 train on Ground-DR without error; the adaptation-module latent
   tracks the encoder latent (report R², no threshold).
5. **3D-RFT sand and calibration.** `sand/rft3d.py`, `sand/rft_action.py`, `cli/calibrate.py`, with the
   offset-CoM composer test of §3 first. *Accept:* `test_rft3d` / `test_fit_rft` pass; the opt-in
   `test_rft_sand_sim` passes on `ovphysx`; the calibration fit converges to a `xi` of the same order as before
   (≈3.5e6 N/m³).

Later, when their branches are ready (not planned here): G1, GM-Loco, robust DR, the sand-adaptation pipeline,
the RMA pipeline (#10), `Bench-Sand`, the offline trainer.

Order rationale: steps 0–2 first, step 2 is the priority; 3 before 4 because RMA trains on the compliant ground
task; 5 last because nothing on master depends on it and the calibration needs the Newton sand of 3b.
