# Where frozen RMA leaves headroom: summary of tracks K, L and M

Written by the lead (track K) on 2026-12-21, updated 09:10 PST. **K and L are final** (memos [`k.md`](k.md) here and
`l.md` on `research/headroom-l` at `76fe54f`). **M was still running: its section is from its status file at
`ab8a456` and is provisional** until it has a memo. All ANYmal-D; every actor reads the simulator's base velocity.

| Hypothesis | Verdict | In one line |
|---|---|---|
| H1: RMA's gap to a ground specialist is in energy, speed tracking and path following, not completion | **Supported on snow and the dry slab; on mud the gap is also in completion; contradicted on ice** | Specialists walk 25 to 40% cheaper and track speed 3 to 4 times better on snow and mud; on ice the specialist only falls less |
| H2: a few parameters on top of frozen RMA close most of that gap in minutes | **Contradicted** | With 192,000 real steps no learned arm closes a real gap on snow, mud, the dry slab or ice; but one hand-set latent offset cuts ice falls from 37% to 4% |
| H3: the learned-ground loop's gains on far-out grounds are real adaptation | **Mixed (provisional): supported on ice, not on deep sand** | Frozen RMA is far worse than the loop on ice; on deep sand it reaches as many targets as the adapted policy, but falls in 23% of episodes against 0% |

## H1 (track K, final): the headroom table

Three RMA seeds, two eval seeds pooled, specialists retrained on Newton 1.9 (two seeds on snow and mud). A gap is real
when it exceeds the range of the three RMA seeds. Memo: [`k.md`](k.md). Full table: [`k-table.md`](k-table.md).

| Ground | Test | Metric | RMA mean [min, max] | Privileged PPO mean [min, max] | Specialist | Real gap? |
|---|---|---|---|---|---|---|
| Rough tiles, PhysX | – | speed error | 0.111 [0.110, 0.112] m/s | 0.122 [0.120, 0.125] | – | – |
| Dry slab 0.8, PhysX | tracking | cost of transport | 0.67 [0.63, 0.70] | 0.78 [0.72, 0.83] | 0.48 | yes |
| Dry slab 0.8, PhysX | tracking | steady speed error | 7.3% [7.1, 7.5] | 8.9% [7.6, 10.8] | 3.6% | yes |
| Slab 0.3, PhysX | tracking | steady speed error | 7.4% [6.5, 7.9] | 8.4% [7.0, 10.1] | 20.0% | RMA better |
| Slab 0.1, PhysX | tracking | steady speed error | 38.0% [32.5, 45.9] | 36.4% [31.9, 41.5] | 55.2% | RMA better |
| Snow | paths | finished | 83% [78, 89] | 44% [34, 51] | 85% [84, 86] | no |
| Snow | paths | cost of transport | 1.52 [1.42, 1.59] | 2.44 [2.13, 2.98] | 1.13 [1.11, 1.15] | yes |
| Snow | tracking | steady speed error | 17.7% [12.8, 20.3] | 29.8% [27.7, 31.3] | 6.0% [5.8, 6.2] | yes |
| Mud | paths | finished | 76% [73, 84] | 35% [29, 39] | 90% [89, 91] | yes |
| Mud | paths | cost of transport | 2.10 [1.82, 2.24] | 3.19 [2.73, 3.78] | 1.25 [1.25, 1.26] | yes |
| Mud | tracking | steady speed error | 32.0% [27.2, 38.2] | 44.0% [39.7, 49.3] | 7.3% [6.9, 7.7] | yes |
| Ice | arena | falls | 38.5% [31, 46] | 19.0% [18, 20] | 10.9% | yes |
| Ice | paths | finished | 55% [43, 69] | 80% [73, 95] | 34% | no |
| Ice | tracking | steady speed error | 40.3% [37.8, 44.5] | 38.2% [33.8, 42.6] | 48.7% | RMA better |

- The gain is tuning to the ground: the dry-slab specialist cannot walk on snow or mud (0% of paths), and training the
  start policy 1,500 more iterations on its own task gains nothing there.
- The price is the usual one: the specialists fall 9 to 13% on rough tiles (snow, mud) and 55% (dry slab), against
  0.7% for RMA.
- Over three seeds each, RMA beats the privileged-critic PPO on tiles, snow and mud, and loses to it on ice.
- Not separated: how much of the cost-of-transport gap comes from the arena task's reward (joint-acceleration penalty
  ten times smaller: -2.5e-8 against -2.5e-7 in the resolved configs) and how much from the ground.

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
- L's strongest competing explanation: the learner and its signal fail, not the parameter count. That is shown on ice
  only. On snow, mud and the slab neither a hand sweep nor 7.4 million steps found a small correction that reaches
  the specialist.

## H3 (track M, provisional): does frozen RMA already get the learned-ground gains?

From M's status at `ab8a456`, on the `nabla-lotf` stack, arena with 20 ms late, noisy ground readings. Targets reached
per episode / falls.

| Ground | Loop's start (random-friction PPO) | Loop, adapted | Frozen RMA | Privileged PPO | Reading |
|---|---|---|---|---|---|
| Corrected ice | 1.70 / 52% | 1.96 / 40% (round 1) | 0.85 / 51% | 1.49 / 60% | RMA does not get the gain: adaptation |
| Mud | 1.15 / 0% | 1.85 / 0% (round 3) | 2.23 / 26% | 2.06 / 16% | RMA reaches more targets but falls; the loop does not fall |
| Deep sand (48 episodes) | 2.00 / 2% | 4.25 / 0% (round 3) | 4.12 / 23% | running | RMA reaches as many targets without adapting, at 23% falls |

- The loop restarted from the stronger privileged PPO (with a new critic): on ice 1.49 / 53% → 2.08 / 41%, so the
  ice gain survives a stronger start; on mud no gain in targets, falls 14% → 8%.
- Still open in M: sand for the privileged PPO, the README's old ice rows on the fixed ice, and the memo.

## What merits the next training budget

**How much data does ground specialization from RMA need? A budget curve on mud, from 1 to 150 million steps.**
K shows a large, repeatable gap on mud (cost of transport 2.10 → 1.25, speed error 32% → 7%, paths finished
76% → 90%). L shows that 192,000 steps do not start to close it and that 7.4 million anchored steps close at most a
third. The specialists got there with about 147 million steps (4,096 robots × 24 steps × 1,500 iterations) from a
PPO start. Nobody has measured the curve in between, or whether L's anchor and fresh blind critic are what held
its long runs back. Run the specialist recipe from the RMA phase-1 actor and from the start PPO, with and without
the anchor, evaluate checkpoints at 1, 3, 10, 30 and 150 million steps, and keep the zero-learning-rate control and
rough tiles. If half the gap needs tens of millions of steps, policy-gradient adaptation in minutes is not the
thesis' case on these grounds.

A cheaper second line, if only one small experiment fits: **a falls-first selection among a handful of fixed latent
offsets on ice**, with longer episodes per candidate and all three RMA seeds. L found a single offset that beats the
ice specialist on falls and that no learner picked; M found ice to be where frozen RMA is weakest and where the
learned-ground loop's gain survives a stronger start.

The strongest negative result: on the grounds where a specialist beats RMA most (snow, mud, dry slab), no update
within minutes of 16-robot data improved on frozen RMA, with 8 parameters or with all of them.

## Compute

Euler works for this repo (install, Newton, PhysX, training); notes for reuse in [`euler.md`](euler.md). Only the
`rtx_pro_4500_blackwell` nodes were used, because the pinned torch build needs a CUDA 13 driver. Evals start 3 to 5
times slower there than on a lab RTX 4070 Ti, training runs at 47,000 steps per second.
