# Track L: small updates on top of the frozen RMA controller

2026-12-21. Branch `research/headroom-l`. Brief: `docs/rma-headroom-handoff.md` (main checkout), hypothesis H2.

## Question

H2: updating a handful of parameters on top of the frozen RMA controller closes most of the gap to a specialist
with minutes of target data, repeats across learner seeds better than full-actor PPO, and loses nothing on familiar
ground once the update is erased.

## Answer

**No, with one finding that points the other way.**

- **With 192,000 real steps (16 robots, 500 PPO iterations, about 64 robot-minutes), no arm closes a real gap on
  snow, mud, the dry slab or ice.** Most arms end slightly worse than the controller they started from. This holds
  for PPO on 8, 16 or 12 parameters, on the adaptation module, on the full actor, and for a gradient-free search of
  the 8 latent numbers.
- **The small arms do repeat better than the full actor, but around zero gain**, so that part of H2 is true and
  not useful.
- **Erasing the update gives back the start controller exactly** (checked on every run). Left in place, the small
  arms of the second recipe cost 0 to 2.5 points of falls on rough tiles.
- **Eight numbers are enough on ice.** A hand-set offset on one latent axis (axis 5 at -1.0) cuts falls in the ice
  arena from 37% to 4%, below K's ice specialist (11%), and falls on ice paths from 25% to 2.5%. It was picked on
  eval seed 8101 out of 35 hand-set candidates and held on the two fresh seeds 8201 and 8202. The learners here did
  not find it from 192k steps. So on ice the limit is the learner and its signal, not the parameter count.
- **With 7.4M steps (1024 robots, 300 iterations) the full actor with the anchor learns ice**: arena falls 7%, 96%
  of paths finished, at 4% falls on rough tiles. The same budget does nothing on snow, mud or the slab.

Every actor here (RMA, the arms, K's specialists) reads the simulator's base velocity.

**Follow-up on RMA seeds 43 and 44 (same day, section "Other RMA seeds"): both conclusions hold.** No learned arm
closes a gap on either seed. A hand-set change of the latent cuts ice falls on all three RMA seeds, so the ice
finding was not seed 42's weakness: every seed's unchanged controller falls in 37 to 42% of ice arena walks. The one
change that means the same on every seed, halving the latent, takes arena falls from 47, 51 and 54 of 128 to 8, 23
and 9. It keeps the targets reached on seeds 43 and 44 and loses a quarter of them on seed 42.

## Setup

- Start: RMA seed 42, `rough/random_rma/model_999.pt` (phase 2; SHA256 9cd33e8d..., export 2610de43...). One RMA
  seed only. On ice it is the weakest of K's three RMA seeds.
- Update model `src/oamt/rma/update.py`: actions = `mlp([obs, gain * phi(history) + offset]) + action_offset`.
  Arms: latent offset (8), latent gain and offset (16), action bias (12), adaptation module (phi), full actor
  (phi, mlp, noise) with an anchor of weight 0.5 to the start controller. Task
  `Oamt-Arena-<Ground>-AnymalD-RmaUpdate`: K's arena training env, fall penalty 2000, 16 robots, blind fresh critic.
- Grounds: snow, mud, dry slab (ice arena with friction 0.8), ice. K's table calls the snow, mud and slab gaps real
  and ice a poor target apart from arena falls.
- Budgets: checkpoints after 51, 151 and 500 updates = 19,584 / 57,984 / 192,000 real steps, critic warm-up included.
- Tests: K's benchmark suite, eval seeds 8201 and 8202 for the tables below (8101 for screening; mud was screened on
  8201). 40 runs per path cell, 48 per tracking cell, 64 per arena cell, 800 on rough tiles, per eval seed.
- Specialist numbers: K's `spec_*` (seed 42), same eval seeds, measured on Kuiper.

## Controls

| Control | Result |
|---|---|
| Fresh update model against the stored RMA export | Identical actions on random inputs (unit test and export check) |
| Frozen arm, zero learning rate, critic warm-up | Actions unchanged (unit tests); the 500-iteration zero-rate run on snow exports as "unchanged" |
| Erased update against the start | Identical actions on random inputs, checked for every exported run (the exporter stops otherwise) |
| No-update copy evaluated beside the arms | Three copies of the same controller on snow paths, seeds 8201/8202: 89%, 90% and 79% finished, falls 5%, 5%, 12.5% |
| Frozen controller under the training noise | Mean training reward with noise 0.2: snow 14 to 16, ice -5, slab 34. The learned arms' reward stays at this level |
| Same checkpoint on rough tiles | In the tables below |
| Hosts | The start controller on ice scores alike on Euler and Kuiper (arena falls 36.7% and 37.5%) |

The third row sets the resolution of the path tests: identical controllers differ by about 10 points of paths
finished. Differences below that are not read as effects anywhere in this memo.

## Results on the final eval seeds (8201, 8202)

Mean over the two eval seeds; with three learner seeds, the mean and [min, max] over learner seeds. All arms at
192k steps. "Search" is the gradient-free search of the latent offset. Full table with every arm, the shares of the
gap and the 7.4M-step runs: `docs/headroom/l-final.md`.

| Ground, metric | Start | Specialist | Latent offset | Latent gain+offset | Full actor | Search |
|---|---|---|---|---|---|---|
| Snow, steady speed error [%] | 12.8 | 6.2 | 12.2 [11.0, 13.4] | 13.3 [12.9, 13.5] | 28.2 [24.0, 31.7] | 15.9 |
| Snow, cost of transport on paths | 1.47 | 1.15 | 1.55 [1.51, 1.60] | 1.50 [1.44, 1.60] | 1.90 [1.66, 2.24] | 1.55 |
| Snow, falls on paths [%] | 5.0 | 5.0 | 10.4 [6.2, 15.0] | 8.8 [6.2, 12.5] | 13.8 [8.8, 20.0] | 6.2 |
| Mud, steady speed error [%] | 29.9 | 7.7 | 26.3 | 28.0 | 41.6 | 24.2 |
| Mud, cost of transport on paths | 1.84 | 1.25 | 1.94 | 2.04 | 2.38 | 1.85 |
| Mud, falls on paths [%] | 7.5 | 6.2 | 6.2 | 13.8 | 37.5 | 3.8 |
| Slab, steady speed error [%] | 7.3 | 3.6 | 7.0 | 7.3 | 9.0 | 7.3 |
| Slab, cost of transport | 0.70 | 0.48 | 0.68 | 0.70 | 0.71 | 0.69 |
| Ice, falls in the arena [%] | 36.7 | 10.9 | 63.0 [59.4, 67.2] | 59.9 [58.6, 61.7] | 43.0 [32.8, 50.8] | 35.9 [21.1, 45.3] |
| Ice, paths finished [%] | 45.0 | 33.8 | 41.7 [35.0, 45.0] | 39.2 [35.0, 41.2] | 40.8 [28.7, 61.3] | 55.8 [52.5, 58.8] |
| Rough tiles, falls [%] (update from snow) | 0.7 | 8.2 | 1.0 [0.4, 1.9] | 0.7 [0.6, 0.9] | 1.0 [0.8, 1.2] | 0.4 |
| Rough tiles, falls [%] (update from ice) | 0.7 | 1.9 | 1.3 [0.9, 1.8] | 1.0 [0.8, 1.2] | 2.4 [0.9, 4.7] | 1.7 [0.5, 3.5] |

- The largest share of a speed or cost gap closed by any 192k-step arm is 26% (search, mud speed error, one learner
  seed);
  the same search is 47% further from the specialist on snow speed error. Nothing is consistent across grounds.
- Action bias and adaptation module: no better (`l-final.md`); action bias on ice raises arena falls to 56%.
- The latent arms trained with PPO make ice clearly worse (arena falls 60% against 37%), on all three learner seeds.
- Budget curves (20k, 60k, 192k steps, one learner seed, screening eval seed): `docs/headroom/l-curve.md`. No arm
  improves with budget; the adaptation module and the full actor start much worse at 20k and recover towards the
  start by 192k.

### Hand-set latent offsets (no learning)

Chosen on eval seed 8101 from 32 single-axis offsets and 3 gains; below on seeds 8201 and 8202.

| Ground, metric | Unchanged (two copies) | Axis 5 at -1.0 | Axis 4 at -0.5 | Axis 4 at -1.0 | Specialist |
|---|---|---|---|---|---|
| Ice, falls in the arena [%] | 36.7, 38.3 | 3.9 | 14.1 | 19.5 | 10.9 |
| Ice, falls on paths [%] | 22.5, 27.5 | 2.5 | 13.8 | 5.0 | 10.0 |
| Ice, paths finished [%] | 45.0, 41.2 | 63.8 | 58.7 | 77.5 | 33.8 |
| Ice, cost of transport on paths | 2.59, 2.67 | 2.26 | 2.61 | 3.03 | 2.38 |

- Dry slab: axis 7 at +1.0 lowers the cost of transport from 0.70 to 0.61 (specialist 0.48) and raises the speed
  error from 7.3% to 11.1%; a trade, not a gain.
- Snow: the offset that looked best on 8101 (axis 1 at -0.5, 95% of paths) did not hold (84% against 89 to 90%).
- Not measured: these offsets on rough tiles. An offset is erased exactly, so this matters only if it stays on.

### Picking among 17 fixed offsets from the same 192k steps

None, and plus or minus 1.0 on each axis; 17 robots, candidates rotated over robots, ranked by summed training
reward (`latent_search.py pick`).

- Ice, three learner seeds: picks axis 1 at -1.0, axis 0 at +1.0, and none. Arena falls 43.8%, 8.6%, 29.7% (the
  8.6% comes with a cost of transport of 3.7 against 2.6). Axis 5
  at -1.0 had the fewest falls or tied for it in two of the three runs and was never picked.
- Snow and slab: picks none. Mud: picks axis 6 at -1.0, which is worse (speed error 34% against 30%).
- In these runs the unchanged controller fell 4 to 9 times in 24 ten-second blocks; the best candidates 3 to 4.
  Ten-second blocks after a reset do not show the difference the 64-episode arena test shows.

### More data: 7.4M steps (1024 robots, 300 iterations, one learner seed)

| Ground, metric | Start | Specialist | Latent offset | Action bias | Adaptation module | Full actor |
|---|---|---|---|---|---|---|
| Ice, falls in the arena [%] | 36.7 | 10.9 | 28.1 | 28.9 | 38.3 | 7.0 |
| Ice, paths finished [%] | 45.0 | 33.8 | 55.0 | 67.5 | 62.5 | 96.2 |
| Snow, steady speed error [%] | 12.8 | 6.2 | 13.0 | 11.4 | 12.2 | 14.5 |
| Mud, steady speed error [%] | 29.9 | 7.7 | 24.4 | 26.0 | 28.6 | 28.4 |
| Slab, cost of transport | 0.70 | 0.48 | 0.70 | 0.71 | 0.72 | 0.68 |
| Rough tiles, falls [%] (update from ice) | 0.7 | 1.9 | 0.8 | 0.4 | 1.0 | 4.1 |

- Ice with the full actor is the one clear learned gain in this track, at 38 times the budget H2 asks about.
- On snow, mud and the slab even 7.4M steps close at most a third of a gap. K's specialists got there from a PPO
  warm start with 4096 robots; an anchor of 0.5 to RMA and a blind fresh critic may be what holds these runs back.

### First recipe (what the brief literally asked)

Adaptive learning rate, the controller's own noise (std 0.44), 10 warm-up updates, no anchor on the small arms.
Every small arm got worse with budget: paths finished on snow and ice go to 0 to 35% at 192k steps and falls on
rough tiles reach up to 64% (`docs/headroom/l-curve-first.md`). The full actor with the anchor stayed level. The
second recipe (noise 0.2, 30 warm-up updates, anchor 0.5 on every arm, fixed rate 1e-3 for the small arms) is what
the tables above use; it removes the damage and not the lack of gain.

## Other RMA seeds (follow-up)

RMA seeds 43 and 44 are K's phase-2 runs on the current stack (`rma_s43_p2`, SHA256 6d0ef2c5...; `rma_s44_p2`,
56b4bf13...). L's start export gives the same actions as K's exports (29a90912..., 3fee0b26...) on random inputs,
difference 0. Everything below is on eval seeds 8201 and 8202, on Euler. The selection of offsets from the robot's
own data, the 60-second retained-against-erased test and the seed-42 offset on fresh eval seeds are the other
session's work: `outputs/headroom-next/REPORT.md` in the main checkout. They are not repeated here.

### Hand-set latent changes on ice

Latent axes are not aligned between RMA seeds, so the 35 candidates were swept again per seed on eval seed 8101
(arena and paths). Rule fixed before the sweeps (`pick_offset.py`): fewest arena falls, ties by path falls, then
paths finished; the best three go to 8201 and 8202 with the unchanged controller. The latent gains 0.5 and 0 mean
the same on every seed and were run for all three. Counts over both eval seeds.

| RMA seed | Policy | Arena falls / 128 | Mean targets | Paths finished / 80 | Path falls / 80 | Paths stuck / 80 | Rough tiles falls / 1600 |
|---|---|---|---|---|---|---|---|
| 42 | Unchanged | 47 | 2.41 | 42 | 18 | 20 | 7 |
| 42 | Gain 0.5 | 8 | 1.76 | 40 | 1 | 39 | 4 |
| 42 | Gain 0 | 3 | 0.99 | 39 | 1 | 40 | 73 |
| 42 | Axis 5 at -1.0 (Kuiper; unchanged there: 49, 2.38, 33, 22, 23) | 5 | 1.80 | 51 | 2 | 27 | not run |
| 43 | Unchanged | 51 | 2.41 | 40 | 30 | 10 | 12 |
| 43 | Gain 0.5 | 23 | 2.85 | 54 | 19 | 7 | 29 |
| 43 | Gain 0 (picked 2nd) | 9 | 2.48 | 57 | 11 | 12 | 65 |
| 43 | Axis 3 at +1.0 (picked 1st) | 5 | 1.95 | 37 | 42 | 1 | 10 |
| 44 | Unchanged | 54 | 2.31 | 45 | 27 | 8 | 8 |
| 44 | Gain 0.5 (picked 2nd) | 9 | 2.36 | 66 | 6 | 8 | 8 |
| 44 | Gain 0 | 14 | 1.79 | 46 | 20 | 14 | 42 |
| 44 | Axis 0 at -1.0 (picked 1st) | 7 | 1.24 | 48 | 2 | 30 | 9 |
| 44 | Axis 4 at -1.0 (picked 3rd) | 16 | 1.95 | 63 | 9 | 8 | 6 |

- **Ice falls are not seed 42's weakness.** The unchanged controller falls in 47, 51 and 54 of 128 arena walks.
- **Some hand-set change cuts arena falls to 9 or fewer of 128 on every seed.** Which single axis does it differs
  per seed, and the single-axis picks with the fewest falls lose mobility (fewer targets; on seed 43 more path falls).
- **Halving the latent is the one common change.** Arena falls drop on all three seeds (8, 23, 9). On seeds 43 and
  44 targets and paths finished go up; on seed 42 targets drop from 2.41 to 1.76 and stuck paths double. Rough tiles
  stay within 4 to 29 falls of 1600 against 7 to 12.
- **Dropping the latent (gain 0) is not free**: 42 to 73 falls of 1600 on rough tiles against 7 to 12.
- A second copy of the unchanged controller (`l_start`, same actions) gave 66 and 48 arena falls of 128 on seeds 43
  and 44 against 51 and 54 above: identical controllers differ by up to 15 walks of 128. Most changes above are
  far beyond that; the weakest, gain 0.5 on seed 43 (51 to 23), is about twice it.
- Not done: gains between 0.5 and 1, the gains on snow and mud, more than two eval seeds.

### Learned arms at 192,000 steps

Second recipe, learner seed 8401, final evals on 8201 and 8202. Seed 42's cells are the earlier numbers (mean of
three learner seeds on snow and ice). Each cell: start / latent offset / anchored full actor.

| Ground, metric | Specialist | RMA seed 42 | RMA seed 43 | RMA seed 44 |
|---|---|---|---|---|
| Snow, steady speed error [%] | 6.2 | 12.8 / 12.2 / 28.2 | 17.3 / 25.4 / 32.7 | 18.8 / 15.9 / 29.4 |
| Snow, cost of transport on paths | 1.15 | 1.47 / 1.55 / 1.90 | 1.56 / 2.13 / 2.25 | 1.56 / 1.62 / 1.72 |
| Snow, falls on paths [%] | 5.0 | 5.0 / 10.4 / 13.8 | 12.5 / 12.5 / 22.5 | 5.0 / 7.5 / 31.2 |
| Mud, steady speed error [%] | 7.7 | 29.9 / 26.3 / 41.6 | 34.9 / 36.9 / 47.7 | 28.1 / 31.8 / 56.2 |
| Mud, cost of transport on paths | 1.25 | 1.84 / 1.94 / 2.38 | 2.26 / 2.45 / 2.65 | 2.35 / 2.03 / 3.11 |
| Mud, paths finished [%] | 88.8 | 81.2 / 73.8 / 36.2 | 60.0 / 58.8 / 45.0 | 65.0 / 78.8 / 30.0 |
| Ice, falls in the arena [%] | 10.9 | 36.7 / 63.0 / 43.0 | 51.6 / 52.3 / 56.2 | 37.5 / 50.8 / 37.5 |
| Ice, paths finished [%] | 33.8 | 45.0 / 41.7 / 40.8 | 53.8 / 48.8 / 40.0 | 65.0 / 31.2 / 71.2 |
| Rough tiles, falls [%] (update from ice) | 1.9 | 0.7 / 1.3 / 2.4 | 0.8 / 0.7 / 2.0 | 0.4 / 1.1 / 1.2 |

- **"No arm closes a gap" holds on seeds 43 and 44.** The full actor is worse than the start on every snow and mud
  row of both seeds. The latent offset is worse or level, with one mixed cell: on seed 44 and mud it lowers the path
  cost of transport (2.35 to 2.03, 29% of the gap) and finishes more paths while its speed error rises (28.1 to
  31.8%). One learner seed; not read as a gain.
- On seed 43 the latent offset does more damage on snow than on seed 42 (paths finished 84% to 49%).
- Erased updates: the exporter checked every run of both seeds against its start (same actions); both jobs exit 0.

### Zero-learning-rate control on ice and mud

500 iterations of the full-actor arm at rate 0, exported as "unchanged" in every case, evaluated beside the start
controller. Counts over 8201 and 8202: zero-rate run / start.

| RMA seed | Ground | Arena falls / 128 | Paths finished / 80 | Path falls / 80 |
|---|---|---|---|---|
| 42 | Ice | 44 / 47 | 40 / 36 | 16 / 18 |
| 42 | Mud | 10 / 8 | 71 / 65 | 4 / 6 |
| 43 | Ice | 57 / 50 | 42 / 41 | 30 / 37 |
| 43 | Mud | 4 / 10 | 58 / 49 | 5 / 8 |

The pipeline with learning switched off returns the start controller; the differences are the size identical copies
show elsewhere. The seed-43 rows exist because the first follow-up job ran this control with the wrong start by
mistake; it is the same control on another seed and is kept.

## Strongest competing explanation

**The learner fails, not the small parameterization.** The evidence is on ice only: a hand-set point in the 8-number
space beats the specialist on falls, and three learners with 192k steps miss it. Reasons that fit the data:

- The training signal does not separate candidates at this budget: ten-second blocks, 16 or 17 robots, a fall
  penalty of 2000 that makes the return variance large. The picker's fall counts (3 against 4) show it.
- PPO's own objective is not improved by any arm (training reward stays at the frozen control's level), and track E
  of the other team saw the same with bounded updates from seconds of mud data (`docs/beyond-eg.md` on
  `research/beyond-eg`).
- The search and PPO optimise training reward with exploration noise; the offset that prevents falls costs speed
  tracking in the arena (speed error 0.29 against 0.26 m/s), which the reward counts.

Against reading too much into the ice result: the changes were found by looking at the test (then confirmed on fresh
seeds); the changes with the fewest falls cost targets or stuck paths on some seeds; and ice is the ground K calls a
poor target. The follow-up removed the earlier caveat of a single RMA seed. That halving the latent helps on every
seed also suggests a simpler reading of the ice finding: on ice the adaptation module's output is partly wrong, and
less of it is better. On snow, mud and
the slab, where the gaps are real, neither the hand sweep nor 7.4M steps found a point that closes them, so there the
simpler reading stands: the frozen controller plus a small correction cannot reach the specialist's gait.

Other limits: 40 to 64 runs per cell with a 10-point spread between identical controllers; snow, slab and the
hand-set and picked offsets were evaluated on Kuiper and mud and ice arms on Euler; the specialists on Kuiper.

## What this suggests next

- A selection rule that sees falls: longer episodes per candidate and a falls-first criterion, on ice, with more RMA
  seeds. The candidate set can stay tiny.
- Do not spend more on PPO over latent offsets at 16 robots.

## Deviations from the brief

- Second recipe added after the first one failed; both reported.
- Checkpoints "50, 150, 500 iterations" are after 51, 151 and 500 updates; warm-up updates count in the budget.
- The no-update copy ran in separate processes with the same seed, not in the same process; it showed that equal
  controllers do not reproduce to the run.
- Screening used eval seed 8101 only (8102 unused); mud was screened directly on 8201.
- Three learner seeds were run for latent offset, latent gain+offset and the full actor on snow and on ice (the brief
  asks for one ground).
- Added beyond the brief: the gradient-free search, the picker, the 7.4M-step runs, mud (K's request), the
  `newton_0.8` benchmark condition (one line in `experiments/benchmark/suite.py`) and arena conditions.
- Ice kept although K calls it a poor target; it is where the hand sweep moved most.
- Several streams shared one GPU in an Euler job. Final evals of snow and slab ran on Kuiper GPU 0, the lab GPU K's
  status file had freed. L used K's free Euler slot (two jobs at once at most).
- L cancelled two of its own Euler jobs (`hl-sweep`, `hl-v2eval`) and stopped its own Kuiper chain before it
  repeated the ice finals. Two Euler jobs ended with exit 1 after training because the launcher passed
  `--iterations 50 150 299`; the 7.4M-step runs were therefore evaluated only at their last checkpoint.
- The zero-rate control was first evaluated on snow paths only; the follow-up added ice and mud.
- Follow-up: seed 42's offsets had been picked from ice paths on 8101; seeds 43 and 44 used the arena-falls rule
  above. Learner seed 8401 only on seeds 43 and 44. The gains job (`hl-gains`) was added to have one change comparable
  across seeds. The zero-rate control ran on RMA seed 43 by mistake in the first job and on seed 42 in the second.

## Jobs

Euler: `/cluster/project/rsl/agoncalve/oamt-headroom-l`, one `rtx_pro_4500_blackwell` per job, launcher
`experiments/headroom/l/job.sbatch <command>`. Learner seed 8401 unless given. Outputs under `logs/headroom_l/` and
`logs/rsl_rl/headroom_l_<ground>/` there, tar in `/cluster/work/rsl/agoncalve/headroom/l-results.tar`, copies on the
Mac in `oamt-headroom-l/logs/`.

| Job | Host, GPU | Revision | Command | Seeds | Output |
|---|---|---|---|---|---|
| `hl-sweep` 25475622 (cancelled by L) | Euler | 323e628 (before rebase) | `check.sh`, `sweep.sh` | eval 8101 | none kept |
| `hl-screen` 25475763 | Euler | 683fa8d | `parallel.sh "screen.sh slab" "screen.sh snow" "screen.sh ice"`, with `sweep.sh 8101` | learner 8401, eval 8101 | `benchmark/v3`, `sweep/` |
| `hl-recipes` 25478444 | Euler | c6b9977 | `parallel.sh "recipes.sh snow" "recipes.sh ice" "recipes.sh slab"` | 8401 | runs tagged `ctrl`, `ctrl02`, `lr0`, `a` to `d` |
| `hl-v2` 25479183 (exit 1: manifest name bug, trainings fine) | Euler | 248f47a | `parallel.sh "recipes.sh <g>; v2.sh <g>"` for snow, ice, slab | 8401 | runs tagged `v2` |
| `hl-v2eval` 25481596 (cancelled by L) | Euler | 573b18f | `evaluate.sh <g> 8101 v2 lr0` | eval 8101 | `benchmark/v3` (part) |
| `hl-third` 25485592 | Euler | c2b4f5b | `third.sh` (v2 evals, learner seeds, 1024-robot runs, sweep on snow and ice paths) | learners 8401 to 8403, eval 8101 | `benchmark/v3`, runs tagged `big` |
| `hl-fourth` 25514153 (exit 1) | Euler | 25e733b | `fourth.sh` (searches and their evals) | learners 8401 to 8403, eval 8101 | `search/`, `benchmark/v3` |
| `hl-mud` 25514298 (exit 1) | Euler | 01770a5 | `mud.sh` | learner 8401, eval 8201 | `headroom_l_mud`, `benchmark/v3` |
| `hl-fmud` 25529953 | Euler | 9a2c8d9 | `OUT=logs/headroom_l/benchmark-final final.sh mud 8401` | eval 8201, 8202 | `benchmark-final/v3` |
| `hl-fice` 25529954 | Euler | 9a2c8d9 | `OUT=... final.sh ice 8401 8402 8403` | eval 8201, 8202 | `benchmark-final/v3` |
| tmux `hrl-final` | Kuiper, GPU 0 | a42aa32 | `OUT=... final.sh snow; final.sh slab` (ice stopped by L, not used) | eval 8201, 8202 | `~/repos/oamt-headroom-l/logs/headroom_l/benchmark-final/v3` |
| tmux `hrl-rep` | Kuiper, GPU 0 | 90ca53f | `replicate.sh` | eval 8201, 8202 | same; zero-rate evals in `benchmark/v3/paths_snow` |
| tmux `hrl-pick` | Kuiper, GPU 0 | 0887abb | `MODE=pick EVAL_SEEDS="8201 8202" search.sh <g> 8201 <seeds>` for ice (8401 to 8403), mud, slab, snow | eval 8201, 8202 | `pick/`, `benchmark-final/v3` |
| `hl-f43` 25567238 | Euler | a205621 | `RMA=43 EXTRA="lr0.sh" followup.sh` (the extra stream inherited RMA=43) | learner 8401; eval 8101, 8201, 8202 | `logs/headroom_l_s43/`, zero-rate evals in `logs/headroom_l/benchmark-final/v3` (hashes b1ef81b9, 81c25503) |
| `hl-f44` 25577873 | Euler | 17b2a0b | `RMA=44 EXTRA="env -u RMA lr0.sh" followup.sh` | learner 8401; eval 8101, 8201, 8202 | `logs/headroom_l_s44/`, seed-42 zero-rate evals in `logs/headroom_l/benchmark-final/v3` (b7532fe9, dbea3f82) |
| `hl-gains` 25593830 | Euler | 137f400 | `gains.sh` | eval 8201, 8202 | `benchmark-final/v3` of each RMA seed's directory |

Tables: `report.py logs/headroom_l/final/v3 <K>/logs/kuiper-results/benchmark/v3` (final, merged from Euler's mud and
ice and Kuiper's snow, slab, hand-set and picked offsets) and `report.py curve logs/headroom_l/benchmark/v3`.
Unit tests: `tests/test_rma_update.py` (18), run on CPU and on Euler.
