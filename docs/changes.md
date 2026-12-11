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
  tile task gets MuJoCo's force-space contact mode on the soft tiles and robot shapes, geom priority for the tiles
  and the `1/sqrt(1-d)` damping correction behind `NEWTON_5766_FIXED` (newton#5766). The old code applied this only
  by hand in the sim2sim script. No-op on PhysX, without a terrain, or on a rigid-only ground.
- **Sim2sim is one command run twice.** Same generator and seed on both sides (no terrain export), same actuator,
  no joint remap. Friction is one coefficient (0.6) per body with PhysX `friction_combine_mode="max"`, so both
  solvers see the same number; the old PhysX half kept multiply with the robot's 0.8/0.6 against the ground's 1.0,
  so old `physx.json` results are not comparable. The Mixed importer records its compliant tiles.
- The Mixed terrain spreads 60 compliant tiles over 8 levels as evenly as the count allows (old behaviour, now
  stated); the tile ground still requires an even split.

## Strip, MPM sand and the eval suite (`src/oamt/strip/`, `src/oamt/sand/mpm.py`) versus `eval_newton`

- **Built from a registered training task** (`--task`, default `Oamt-Bench-Flat-AnymalD`), which also moves the
  strip onto the rough task's MuJoCo-Warp preset (pyramidal cone, impratio 1) instead of the flat task's (elliptic,
  impratio 100).
- **Fall height measured from the pit floor** (`strip/metrics.py`); the old criterion used the absolute base height,
  which counted a robot standing on a pit floor deeper than 0.2 m as fallen.
- Both changes make the old suite results incomparable: `SUITE_VERSION` is 2.
- Ramp rotations are two axis-angle cases in numpy (no scipy); `_generate_grid_particles` stays a private import
  (no public lattice API in 3.0.0); `substeps=1` for newton#5517 and `reset_solver_state(flags=PARTICLE)` keep their
  upstream reasons.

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

## 3D-RFT sand and calibration (`src/oamt/sand/rft3d.py`, `rft_kernels.py`, `rft_action.py`, `contacts.py`, `calibration.py`, `oamt-calibrate`)

- Numerically the same model and the same calibration as the old repo (fit of the stored data: xi 3.54e6 N/m³
  against the old 3.5e6). The record is plain dataclasses + JSON instead of pydantic; scipy is a dependency for the
  Nelder-Mead fit.
- The wrench lever stays hand-computed about the CoM: Isaac Lab 3's composer `positions=` path takes one point per
  body, so it cannot carry a distributed load's moment. The wrench is applied per physics substep on PhysX and once
  per env step on Newton (Newton handles the decimation itself).
- `NEWTON_SAND_MU06` keeps the old repo's fit numbers; `reset_root_on_sand` and the preset wait for the first sand
  task (`Bench-Sand` is deferred). The 60 coefficients match the authors' SI Table S3 (arXiv v1 and v3), so the
  `c3^16` "typo" GM-Loco mentions is not one; its plastic rule (a rising element feels no stress) is `plastic=True`.
- The wrench is a Warp kernel (`rft_kernels.rft_wrench`): one thread per element, a skip for elements above the sand,
  atomic sums per body. On a 4090 with 4096 envs it costs 0.12-0.13 ms per substep against torch's 4-4.7 ms, for the
  same forces (3e-7 relative).
- The sand can lie in tiles of the terrain (`terrain=True`): each element looks up the sand under it in the
  generator's tile grid (`SandTiles`, one depth per tile, none within the rim of a tile's edge), so a foot starts and
  stops feeling it as it crosses into and out of a pit. The material (xi, mu) is drawn per env on reset.
- Elastoplastic 3D-RFT (`ElastoplasticCfg`, on by default in the Mixed-Sand tasks). 3D-RFT's stress flips with the
  sign of the velocity, so applied explicitly per 5 ms substep to a light link (an ANYmal foot is 0.3 kg, a G1 ankle
  0.4) it chatters: the foot reverses every substep at ~1.5 m/s. Each body in the sand now has an anchor; the sand is
  a spring of 10^4 N/m from the anchor to the body until the spring's force reaches 3D-RFT's resistance to moving
  that way, where it yields (the force is 3D-RFT's, the anchor follows). A 40 N s/m drag damps what is left. A
  standing ANYmal's feet in sand then move at 0.3 m/s RMS (0.2 on rigid ground) and the sand carries 0.9 of its
  weight.
- Mixed-Sand tasks (`Oamt-Bench-Mixed-Sand-{AnymalD,G1}`, `-Rma`, `-Rma-Adapt`): half the Mixed compliant columns
  become sand pits, 5 cm deep in the first curriculum row to 30 cm in the last. A pit is a rigid floor below the
  sand, a rim up to z = 0 and a collision-free top at z = 0 that the height scans hit. The contact sensor does not
  see the sand, so the air-time and slide rewards count a foot the sand carries (over 1 N) as in contact
  (`contacts.py`); a base below the sand's surface ends the episode; the RMA env factors add the sand's depth under
  each foot and its material.
