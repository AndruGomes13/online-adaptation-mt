# Where frozen RMA leaves headroom: summary of tracks K, L and M

Written by the lead (track K) on 2026-12-21, updated the same evening after the follow-ups. **K, L and M are final**:
[`k.md`](k.md) here, `l.md` on `research/headroom-l` at `e4df93a`, `m.md` on `research/headroom-m` at `a0c9112`.
Results of the user's other session ("headroom-next", `outputs/headroom-next/REPORT.md` in the main checkout, interim
report of 21 Dec 11:42) are cited where they answer a question left open here. All ANYmal-D; every actor reads the
simulator's base velocity.

| Hypothesis | Verdict | In one line |
|---|---|---|
| H1: RMA's gap to a ground specialist is in energy, speed tracking and path following, not completion | **Supported on snow and the dry slab; on mud the gap is also in completion; contradicted on ice** (unchanged) | Specialists walk 25 to 40% cheaper and track speed 3 to 4 times better on snow and mud, also when trained with RMA's reward; on ice the specialist only falls less |
| H2: a few parameters on top of frozen RMA close most of that gap in minutes | **Contradicted** (unchanged, now on three RMA seeds) | With 192,000 real steps no learned arm closes a real gap on any RMA seed; hand-set latent changes cut ice falls on every seed, but which one differs per seed |
| H3: the learned-ground loop's gains on far-out grounds are real adaptation | **Supported on ice, contradicted on deep sand, mixed on mud** (final; was provisional) | No frozen controller of seven gets the loop's ice numbers; on deep sand a frozen privileged PPO reaches more targets than the adapted policy |

## What the follow-ups changed

- **No verdict changed.** H3 went from provisional to final, with deep sand now contradicted outright.
- **H1.** RMA seed 42 was retrained on the current stack, so the three RMA seeds are matched. Every snow, mud and
  dry-slab row stands. The old seed 42 was the best of the RMA students on snow and mud and an outlier on ice; with
  it replaced, two ice rows changed from "no" to "RMA better than the specialist" (paths finished, cost of
  transport). The joint-acceleration penalty of the arena task is ten times smaller than RMA's, not a hundred.
- **H1's open question is closed**: the other session's specialists with RMA's own reward keep the snow and mud gaps.
- **The `longer` control, retrained**, still has none of the specialists' cost or tracking, but it finishes 99% of
  the snow paths: completion on snow is not a specialist gain.
- **Rates on the Newton grounds are noisier than the table assumed**: the same policy and eval seed differ by up to
  15 points of falls or completion between two hosts. Cost of transport and speed error repeat. Rate gaps under 15
  points are not read as real anywhere below.
- **H2.** Seeds 43 and 44 repeat the negative result. Ice falls are not a weakness of seed 42 alone.
- **H3.** Three training seeds per frozen controller on ice and mud: same reading.

## H1 (track K, final): the headroom table

Three RMA seeds trained on this stack, two eval seeds pooled, specialists retrained on Newton 1.9 (two seeds on snow
and mud). A gap is real when it exceeds the range of the three RMA seeds and, for fall and completion rates on the
Newton grounds, 15 points. Memo: [`k.md`](k.md). Full table, with the old-stack RMA seed 42 in its own column:
[`k-table.md`](k-table.md).

| Ground | Test | Metric | RMA mean [min, max] | Privileged PPO mean [min, max] | Specialist | Real gap? |
|---|---|---|---|---|---|---|
| Rough tiles, PhysX | – | speed error | 0.111 [0.110, 0.113] m/s | 0.122 [0.120, 0.125] | – | – |
| Dry slab 0.8, PhysX | tracking | cost of transport | 0.69 [0.63, 0.74] | 0.78 [0.72, 0.83] | 0.48 | yes |
| Dry slab 0.8, PhysX | tracking | steady speed error | 8.0% [7.1, 9.4] | 8.9% [7.6, 10.8] | 3.6% | yes |
| Slab 0.3, PhysX | tracking | steady speed error | 8.5% [7.8, 9.9] | 8.4% [7.0, 10.1] | 20.0% | RMA better |
| Slab 0.1, PhysX | tracking | steady speed error | 36.2% [32.5, 40.7] | 36.4% [31.9, 41.5] | 55.2% | RMA better |
| Snow | paths | finished | 80% [78, 84] | 44% [34, 51] | 85% [84, 86] | no |
| Snow | paths | cost of transport | 1.55 [1.52, 1.59] | 2.44 [2.13, 2.98] | 1.13 [1.11, 1.15] | yes |
| Snow | tracking | steady speed error | 18.6% [15.4, 20.3] | 29.8% [27.7, 31.3] | 6.0% [5.8, 6.2] | yes |
| Mud | paths | finished | 75% [73, 79] | 35% [29, 39] | 90% [89, 91] | yes (15 points; 20 with RMA evaluated on the other host) |
| Mud | paths | cost of transport | 2.11 [1.85, 2.24] | 3.19 [2.73, 3.78] | 1.25 [1.25, 1.26] | yes |
| Mud | tracking | steady speed error | 33.5% [30.6, 38.2] | 44.0% [39.7, 49.3] | 7.3% [6.9, 7.7] | yes |
| Ice | arena | falls | 44.3% [31, 56] | 19.0% [18, 20] | 10.9% | yes |
| Ice | paths | finished | 58% [51, 69] | 80% [73, 95] | 34% | RMA better |
| Ice | paths | cost of transport | 1.69 [1.63, 1.73] | 1.77 [1.59, 1.96] | 2.38 | RMA better |
| Ice | tracking | steady speed error | 39.0% [37.8, 40.7] | 38.2% [33.8, 42.6] | 48.7% | RMA better |

- The gain is tuning to the ground: the dry-slab specialist cannot walk on snow or mud (0% of paths). Training the
  start policy 1,500 more iterations on its own task (retrained on this stack) leaves cost of transport at 2.22 on
  snow paths and 2.93 on mud against the specialists' 1.13 and 1.25, though it finishes 99% of the snow paths and
  75% of the mud paths.
- **The reward does not explain it** (other session): specialists trained in the same arena with RMA's phase-1
  reward have path cost of transport 1.15 on snow and 1.25 on mud against RMA's 1.52 and 2.10, and speed error 0.168
  and 0.147 m/s against 0.223 and 0.301. Simulator and architecture still differ between specialist and RMA.
- **One policy for both grounds is no replacement for RMA** (other session): trained on snow and mud in alternation,
  it falls in 10 to 17% of trials on the Newton tiles against 0.3 to 0.6% for RMA, and its mud result reversed
  between its two runs.
- The price is the usual one: the specialists fall 9 to 13% on rough tiles (snow, mud) and 55% (dry slab), against
  0.7% for RMA.
- Over three seeds each, RMA beats the privileged-critic PPO on tiles, snow and mud, and loses to it on ice. The
  privileged PPO seeds are old-stack checkpoints; only RMA and the control were retrained.

## H2 (track L, final): a small update on top of frozen RMA

From `l.md` on `research/headroom-l`. Start: RMA seed 42. PPO in the arena with 16 robots, 192,000 real steps (about
64 robot-minutes); eval seeds 8201 and 8202; mean [min, max] over three learner seeds where there are three.
The specialist column is K's seed-42 specialist.

| Ground, metric | Start (frozen RMA) | Specialist | Latent offset (8) | Latent gain and offset (16) | Full actor, anchored | Gradient-free search (8) |
|---|---|---|---|---|---|---|
| Snow, steady speed error | 12.8% | 6.2% | 12.2% [11.0, 13.4] | 13.3% [12.9, 13.5] | 28.2% [24.0, 31.7] | 15.9% |
| Snow, cost of transport on paths | 1.47 | 1.15 | 1.55 [1.51, 1.60] | 1.50 [1.44, 1.60] | 1.90 [1.66, 2.24] | 1.55 |
| Mud, steady speed error | 29.9% | 7.7% | 26.3% | 28.0% | 41.6% | 24.2% |
| Mud, cost of transport on paths | 1.84 | 1.25 | 1.94 | 2.04 | 2.38 | 1.85 |
| Dry slab, cost of transport | 0.70 | 0.48 | 0.68 | 0.70 | 0.71 | 0.69 |
| Ice, falls in the arena | 36.7% | 10.9% | 63.0% [59, 67] | 59.9% [59, 62] | 43.0% [33, 51] | 35.9% [21, 45] |
| Rough tiles, falls (update from snow) | 0.7% | 8.2% | 1.0% | 0.7% | 1.0% | 0.4% |

The curve, gap closed against real steps: flat at zero or below for every arm at 20,000, 60,000 and 192,000 steps
(`l-curve.md` on L's branch); the adaptation module and the full actor start much worse and drift back toward the
start. The largest share of a real gap closed by any arm at 192,000 steps is 26% (search, mud speed error, one
learner seed), and nothing repeats across grounds.

- **Repeatability:** the small arms repeat better than the full actor across learner seeds, around zero gain.
- **Erasing the update** returns the start controller exactly, checked on every run; left in place, the small arms
  cost 0 to 2.5 points of falls on rough tiles.
- **Eight numbers are enough on ice, if someone picks them.** A hand-set offset on one latent axis (axis 5 at −1.0)
  cuts arena falls from 37% to 4% (specialist 11%) and raises paths finished from 45% to 64%. It was chosen on eval
  seed 8101 and held on 8201 and 8202. Three PPO learners, the search, and a picker over 17 fixed offsets all missed
  it from 192,000 steps. One RMA seed, the weakest of the three on ice.
- **With 7.4 million steps** (1,024 robots, 300 iterations, one learner seed) the anchored full actor learns ice
  (arena falls 7%, 96% of paths finished, 4% falls on rough tiles). The same budget closes at most a third of a gap
  on snow, mud or the slab.
- Identical controllers differ by about 10 points of paths finished between runs, so L reads no path difference
  below that.
- **Follow-up, RMA seeds 43 and 44** (`l.md`, "Other RMA seeds"; one learner seed each): the full actor is worse
  than its start on every snow and mud row of both seeds, and the latent offset is worse or level, with one mixed
  cell (seed 44, mud: path cost of transport 2.35 to 2.03 while speed error rises). The seed-42 rows above started
  from the old-stack RMA seed 42, the strongest RMA student on snow and mud.
- **Follow-up, hand-set latent changes on ice, per seed.** The unchanged controller falls in 47, 51 and 54 of 128
  arena walks on seeds 42, 43 and 44, so ice falls are not seed 42's weakness. On every seed some hand-set change
  brings that to 9 or fewer, but the axis differs per seed and the single-axis picks with the fewest falls lose
  mobility. Halving the latent is the one change common to all seeds (8, 23 and 9 falls of 128); on seed 42 it costs
  targets (2.41 to 1.76).
- **Can the robot pick the offset itself?** (other session.) Not shown. On RMA seed 42 a selector over 17 fixed
  choices ended on the hand-picked offset after 191,760 steps and 69 probe falls, and against the unchanged
  controller on fresh eval seeds arena falls went from 51 to 13 of 128 while targets fell from 2.29 to 1.80. No
  selection beat the fixed controls with mobility kept; on mud both selectors made things worse (72 of 80 paths
  finished unchanged, 45 and 52 selected). In its 60-second test, keeping the probe's winner raised ice falls
  against erasing it (24 against 10 over the last 40 seconds).
- L's strongest competing explanation: the learner and its signal fail, not the parameter count. That is shown on ice
  only. On snow, mud and the slab neither a hand sweep nor 7.4 million steps found a small correction that reaches
  the specialist.

## H3 (track M, final): does a frozen controller already get the learned-ground gains?

From `m.md` on `research/headroom-m`, on the `nabla-lotf` stack (Newton 1.6.1), arena with 20 ms late, noisy
readings. Targets reached per 20 s episode / falls. Ice and mud: 256 episodes times 3 episode seeds; training seeds
42 / 43 / 44 where three are given. "Privileged base" is the privileged-critic first phase of the RWM-U recipe.

| Ground | Loop's start (random-friction PPO) | Loop, adapted | Frozen RMA 42 / 43 / 44 | Privileged base 42 / 43 / 44 | Privileged PPO, plain | Verdict |
|---|---|---|---|---|---|---|
| Corrected ice | 1.70 / 52% | 1.96 / 40% | 0.85 / 51%, 1.43 / 77%, 1.14 / 63% | 1.68 / 54%, 1.83 / 61%, 1.74 / 60% | 1.49 / 60% | supported |
| Mud | 1.15 / 0.3% | 1.85 / 0.3% | 2.23 / 26%, 2.35 / 25%, 2.12 / 31% | 1.75 / 15%, 1.80 / 23%, 1.80 / 14% | 2.07 / 16% | mixed |
| Deep sand | 2.00 / 1 of 48 | 4.25 / 0 of 48 | 4.12 / 11 of 48 (seed 42) | – | 4.62 / 1 of 24 | contradicted |

- **Ice: adaptation.** None of the seven frozen policies reaches the adapted policy, with late or with exact
  readings, and frozen RMA is the weakest on all three seeds. Restarted from the privileged PPO with a new critic
  the loop still gains (1.49 / 53% to 2.08 / 41%). With exact state it removes almost all falls (13-18% to 0-3%),
  and fitting the friction alone is enough.
- **Deep sand: robustness, not adaptation.** The frozen privileged PPO reaches more targets than the adapted policy
  with 1 fall in 24 episodes; frozen RMA matches the targets but falls in 23% of episodes. One training seed; the
  other session reports the same batches (privileged PPO 4.625 targets and one fall against RMA's 4.042 and four
  over batches 100 to 103) and is completing the rest.
- **Mud: mixed.** Frozen controllers reach the adapted policy's targets or more but fall 14 to 31% of the time
  (7 to 10% with exact state) against under 1%. From the stronger start the loop gains no targets.
- The late, noisy readings cost as much as the ground: on ice they take the start policy from 14% to 52% falls.
- Between training seeds the fall rate moves by up to 26 points on ice and 9 on mud.

## What merits the next training budget

**How much data does ground specialization from RMA need? A budget curve on mud, from 1 to 150 million steps.**
K shows a large, repeatable gap on mud (cost of transport 2.11 → 1.25, speed error 34% → 7%, paths finished
75% → 90%), and the other session shows it survives RMA's own reward. L shows that 192,000 steps do not start to close it and that 7.4 million anchored steps close at most a
third. The specialists got there with about 147 million steps (4,096 robots × 24 steps × 1,500 iterations) from a
PPO start. Nobody has measured the curve in between, or whether L's anchor and fresh blind critic are what held
its long runs back. Run the specialist recipe from the RMA phase-1 actor and from the start PPO, with and without
the anchor, evaluate checkpoints at 1, 3, 10, 30 and 150 million steps, and keep the zero-learning-rate control and
rough tiles. If half the gap needs tens of millions of steps, policy-gradient adaptation in minutes is not the
thesis' case on these grounds.

The second line proposed here before, a falls-first selection among fixed latent offsets on ice, has since been
run by the other session and by L's follow-up: selection from the robot's own data did not beat a fixed choice with
mobility kept, and the useful axis differs per RMA seed. What is left of it is narrower: **halving the latent on
ice**, the one change that cut falls on all three seeds, with gains between 0.5 and 1 and a mobility threshold fixed
beforehand. It is a fixed correction, not online learning.

The strongest negative result: on the grounds where a specialist beats RMA most (snow, mud, dry slab), no update
within minutes of 16-robot data improved on frozen RMA, with 8 parameters or with all of them.

## Compute

Euler works for this repo (install, Newton, PhysX, training); notes for reuse in [`euler.md`](euler.md). Only the
`rtx_pro_4500_blackwell` nodes were used, because the pinned torch build needs a CUDA 13 driver. Evals start 3 to 5
times slower there than on a lab RTX 4070 Ti, training runs at 47,000 steps per second. The follow-up ran on Euler
only: one 3 h 20 job for both retrainings and their evaluations, one 41 min job for the host check. The Euler
checkout is now updated only while no job runs from it (`experiments/headroom/euler/sync.sh`).
