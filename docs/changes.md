# Significant changes from the old repo and from upstream

What changed in substance during the port from `robotic_world_model` (Isaac Lab 2.3 training + `eval_newton`)
and from the authors' `rsl_rl_rwm`. Everything not listed here is verbatim or a mechanical API translation.
The audit and the step plan are in `porting.md`; the RWM file-by-file provenance is in `src/oamt/rwm/UPSTREAM.md`.

## Cross-cutting, new in this repo

- **Pinned joint and body order** (`tasks/anymal_d/common.py`, `pin_joint_order`). PhysX parses the ANYmal-D articulation
  by joint type, Newton by leg. Every task pins explicit joint lists and contact-body lists with `preserve_order`,
  so policies transfer between backends. Evidence: the step-1 ovphysx policy on Newton fell in 81 % of episodes
  unpinned, 6 % pinned. `STATE_MEAN` / `STATE_STD` of the RWM state normalizer are in this (PhysX) order.
- **One stack, `physics=` preset.** Training on ovphysx (kitless), evaluation on ovphysx or Newton, selected per
  run. The task bases set ovphysx as the default where Isaac Lab's flat and rough configs pick Newton. Gone: the
  second venv, `policy_io` manifests, TorchScript hand-off, joint remapping, `terrain.npz` export.
- **Runner factory patched** (`cli/train.py`, `cli/play.py`, `cli/_rsl_rl.py`). Isaac Lab 3.0.0 hard-codes the
  two stock runners; the patch resolves the runner by `class_name`, which is what makes the MBPO runner and the
  RMA distillation runner usable from `oamt-train`.
- **Import order.** Importing the env classes or the shape spawners loads USD, which must wait for Kit on Isaac
  Sim; task modules import them type-only or lazily. The eval CLI itself is kitless-only (ovphysx / Newton).

## RWM / RWM-U (`src/oamt/rwm/`) versus `rsl_rl_rwm` 18eebcd

- **rsl_rl 6 instead of a vendored rsl_rl 3.** Separate actor and critic models; `process_env_step` returns a step
  dict; rsl_rl's own `PPO.compute_returns` / `PPO.update` run on the imagination rollouts through a storage-swap
  helper and `_CombinedStorage` (real + imagination mini-batches), instead of a copied PPO update. Logging goes
  through rsl_rl's `Logger` (`Loss/system_dynamics_*`); the authors' PCA and trajectory figures are not ported.
- **`joint_acc` imagination reward term.** Upstream differenced the joint velocity against the joint-position slice
  of the policy observation. The port differences against the joint velocity of the state the policy observed,
  taken from the history the dynamics model used. Kept for correctness; the one-seed A/B is unfavourable
  (fall rate 0.429 vs 0.312 with the upstream term; old 3-seed spread with the penalty was 0.23–0.72).
- **Replay ring ordered oldest first before sampling.** Upstream sampled windows across the ring's write position,
  splicing the newest steps onto data a full buffer older: about 4 % of training windows at 1000 slots and 40-step
  windows, most 400-step evaluation windows. Tested in `tests/test_rwm.py`.
- **Contact and termination labels from normal forces** (`tasks/mdp.py`, `body_contact`). Isaac Lab 3's own
  base-contact termination and undesired-contact reward read normal forces (Isaac Lab 2 read total forces), so the
  dynamics model's heads now learn the events the env uses.
- **Guards.** The autoregressive error waits for a full evaluation window (upstream logged 0 / 0 on the zero-padded
  buffer); a finetune with `load_system_dynamics` and no `--checkpoint` refuses to start (upstream forced the load
  through `resume`); the `imagination_infos` crash during pretraining from the old repo is fixed.
- **Dropped:** `valid_env_mask` (always ones upstream), the offline trainer, the plotter.
- **Kept as upstream, candidates for an A/B** (recorded in `UPSTREAM.md`): in imagination the GRU never sees its
  32-step history (history cut to one step every rollout and every imagined reset); replay windows avoid
  base-contact terminations but not time-out resets; a resumed pretraining re-initialises the ensemble.

## Benchmark grounds and sim-to-sim (`src/oamt/terrain/`, `oamt-eval sim2sim`) versus the old repo

- **Compliant tiles carry both backends' compliance on one material**: the PhysX compliant-contact spring
  (`PhysxMaterialCfg`) and Newton's contact stiffness / damping (`NewtonMaterialCfg`) as one fragment list. The old
  PhysX-only importer plus the Newton-side rebuild from `terrain.npz` are gone. `Ground-{Hard,Soft,DR}` became the
  `Bench-Compliant{,-Hard,-Soft}` variants.
- **Newton contact switch as a startup event** (`terrain/mujoco_contacts.py`, `EventsCfgTiles`). On Newton every
  tile task gets MuJoCo's force-space contact mode on the soft tiles and robot shapes, geom priority and impedance 0.5
  for the tiles and the `1/sqrt(1-d)` damping correction behind `NEWTON_5766_FIXED` (newton#5766). The old code
  applied this only by hand in the sim2sim script. No-op on PhysX, without a terrain, or on a rigid-only ground.
- **Sim2sim is one command run twice.** Same generator and seed on both sides (no terrain export), same actuator,
  no joint remap. Friction is one coefficient (0.6) per body with PhysX `friction_combine_mode="max"`, so both
  solvers see the same number; the old PhysX half kept multiply with the robot's 0.8/0.6 against the ground's 1.0,
  so old `physx.json` results are not comparable. The Mixed importer records its compliant tiles.
- The Mixed terrain spreads 60 compliant tiles over 8 levels as evenly as the count allows (old behaviour, now
  stated); the tile ground still requires an even split.

## Strip, MPM sand and the eval suite (`src/oamt/strip/`, `src/oamt/sand/mpm.py`) versus `eval_newton`

- **Built from a registered training task** (`--task`, default `Oamt-Bench-Flat-AnymalD`), so the strip runs on that
  task's MuJoCo-Warp settings (elliptic cone, impratio 100).
- **Fall height measured from the pit floor** (`strip/metrics.py`); the old criterion used the absolute base height,
  which counted a robot standing on a pit floor deeper than 0.2 m as fallen.
- Both changes make the old suite results incomparable.
- **Sand thrown off the strip is not a divergence** (`sand_diverged`): a fast particle below `FALLEN_Z` (-2 m, env
  frame) no longer counts; a non-finite one still does. A particle a foot throws past the strip's edge falls freely
  past `MAX_SAND_SPEED` and ended healthy episodes as diverged.
- Ramp rotations are two axis-angle cases in numpy (no scipy); `_generate_grid_particles` stays a private import
  (no public lattice API in 3.0.0); `substeps=1` for newton#5517 and `reset_solver_state(flags=PARTICLE)` keep their
  upstream reasons.
- **One shared MPM grid with a particle stress warm start** (`separate_worlds=False`). Newton 1.6.1's per-world grids
  weaken the sand of worlds packed beside each other (a pushed box meets 180-270 N instead of about 340 N; fixed in
  Newton 1.9). 4-env strip runs on per-world grids crossed 1/24 with 2 blow-ups; on the shared grid 12/28 with 1,
  close to one world alone (6/12). The envs' sand and colliders are kept apart only by their spacing (the sand ground
  refuses envs closer than 0.5 m), so a blow-up can throw particles into a neighbour's. Newton (1.6.1 to 1.9.0)
  refuses per-env resets on a shared grid, so `mpm.py` patches its private check (`_validate_reset_warmstart_fields`)
  on 1.6.1 and 1.9.0, whose source shows the particle warm start never reads the refused field. MPM results from
  before this change are not comparable.

## RMA (`src/oamt/rma/`) versus the old `rsl_rl_rwm` RMA modules

- **rsl_rl 6 model / algorithm split.** Phase 1 is `RMAActor(MLPModel)` whose MLP takes `[policy obs, mu(env
  factors)]` and accepts `latent=` to be driven by an estimate; phase 2 is `RMAAdaptation(Distillation)` with a
  latent-space loss whose student is the adaptation module alone, the frozen actor bound as a plain attribute (the
  old code nested the teacher inside a student-teacher module). A phase-1 checkpoint loads through rsl_rl's own
  `actor_state_dict` → teacher path. Keep the default `--resume_optimizer_state` for phase 2.
- **Env factors.** The mass feature is `log(m / m0) / log(1.25)`: the stock event scales the mass by [1/1.25, 1.25],
  so the old `/ 5 kg` assumed a range the event never used. Mass and CoM come from the backend-agnostic articulation
  data, captured before the startup events.
- **Exports.** Both models have JIT / ONNX exports taking `(obs, env_factors)` and `(obs, history)`; rsl_rl's own
  exporters drop the encoder and the latent, which made `oamt-play` fail.
- Deferred with the old `rma` branch: the DR-Asym baseline, the `anymal_d_ground_rma` pipeline and its studies.

## 3D-RFT sand and calibration (`src/oamt/sand/`: `rft3d.py`, `rft_kernels.py`, `rft_action.py`, `contacts.py`, ...)

- Numerically the same model as the old repo. The stored recording was redone on the shared MPM grid (above): its
  fit moved from xi 3.5e6 to 4.4e6 N/m³ (`rho_c` 3310 to 4200; `oamt-calibrate fit` on Linux, where it is
  repeatable; the loss is jagged in xi, so other platforms can land elsewhere). The record is plain dataclasses + JSON
  instead of pydantic; scipy is a dependency for the Nelder-Mead fit.
- The wrench lever stays hand-computed about the CoM: Isaac Lab 3's composer `positions=` path takes one point per
  body, so it cannot carry a distributed load's moment. The wrench is applied per physics substep on PhysX and once
  per env step on Newton (Newton handles the decimation itself).
- `NEWTON_SAND_MU06` takes that fit's xi (its `mu_surf` and `v_eps` stay the old repo's); `reset_root_on_sand` and
  the preset wait for the first sand task (`Bench-Sand` is deferred). `RFT_COEFFICIENTS` and the basis order match the
  paper's SI Table S3 term for term (rechecked against the PNAS supplement; no `c3^16` typo here).
- The wrench is a Warp kernel (`rft_kernels.rft_wrench`): one thread per element, a skip for elements above the sand,
  atomic sums per body. On a 4090 with 4096 envs it costs 0.12-0.13 ms per substep against torch's 4-4.7 ms, for the
  same forces (3e-7 relative).
- The sand can lie in tiles of the terrain (`terrain=True`): each element looks up the sand under it in the
  generator's tile grid (`SandTiles`, one depth per tile, none within the rim of a tile's edge), so a foot starts and
  stops feeling it as it crosses into and out of a pit. The material (xi, mu) is drawn per env on reset.
- Elastoplastic 3D-RFT (`ElastoplasticCfg`, on in Mixed-Sand): pure 3D-RFT, applied explicitly per 5 ms substep to
  a 0.3 kg foot, chatters at ~1.5 m/s. Instead each body in the sand holds to an anchor by a 10^4 N/m spring that
  yields at 3D-RFT's resistance, plus a 40 N s/m drag capped at that resistance (it also acts while the sand
  yields). A standing ANYmal's feet in sand move at 0.3 m/s RMS (0.2 on rigid ground). Below yield the spring gives
  its energy back, so firm sand bounces: after a slow press of a foot to 147 N, 17% of the work returns at rho_c 500,
  37% at 1150 and 88% at 3310.
- Mixed-Sand (`Oamt-Bench-Mixed-Sand-AnymalD`, PPO): the Mixed terrain with 5 of its 20 columns as sand pits (5
  compliant, 10 rough), 5 cm deep in the first curriculum row to 30 cm in the last; a pit is a rigid floor and rim.
  The contact sensor does not see the sand, so the air-time reward also counts a foot the sand pushes over 1 N as in
  contact (`contacts.py`); a base below the sand's surface ends the episode.
  Its sand reaches down to rho_c 500: at 15 kg, a 3.15 cm ANYmal-D foot sphere sinks 2.3 cm in RFT at rho_c 3310,
  7.9 cm in the strip's MPM sand and 1.5 cm in its firm sand (friction 0.9), both on #57's shared grid.
