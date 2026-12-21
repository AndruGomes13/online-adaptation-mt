# Where frozen RMA leaves headroom: summary of tracks K, L and M

Written by the lead (track K) on 2026-12-21, 08:15 PST. **K is final. L and M were still running then: their
sections are from their status files at commits `b58262d` (L) and `b222aa3` (M) and are provisional** until each has
a memo (`l.md`, `m.md` on its branch). All ANYmal-D; every actor reads the simulator's base velocity.

| Hypothesis | Verdict | In one line |
|---|---|---|
| H1: RMA's gap to a ground specialist is in energy, speed tracking and path following, not completion | **Supported on snow and the dry slab; on mud the gap is also in completion; contradicted on ice** | Specialists walk 25 to 40% cheaper and track speed 3 to 4 times better on snow and mud; on ice the specialist only falls less |
| H2: a few parameters on top of frozen RMA close most of that gap in minutes | **Contradicted so far (provisional)** | With 192,000 real steps no learned arm closed any of the gap on snow, mud or ice; some hand-set latent offsets do cut falls on ice |
| H3: the learned-ground loop's gains on far-out grounds are real adaptation | **Mixed (provisional): supported on ice, contradicted on deep sand** | Frozen RMA is worse than the loop's start on ice, but on deep sand it already beats the adapted policy |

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
  a hundred times smaller) and how much from the ground.

## H2 (track L, provisional): a small update on top of frozen RMA

From L's status and `l-curve.md` at `b58262d`: one learner seed (8401), RMA seed 42, 16 robots, PPO in the arena,
measured at about 20,000, 60,000 and 192,000 real steps. Numbers at 192,000 steps, snow on eval seed 8101 and mud on
8201; the specialist column is K's.

| Ground, metric | Start (frozen RMA) | Latent offset (8) | Latent gain and offset (16) | Action bias (12) | Adaptation module | Full actor, anchored | Specialist |
|---|---|---|---|---|---|---|---|
| Snow, steady speed error | 10.2% | 14.5% | 12.6% | 16.3% | 18.4% | 28.1% | 6.0% |
| Snow, cost of transport on paths | 1.44 | 1.52 | 1.46 | 1.44 | 1.86 | 1.94 | 1.13 |
| Snow, paths finished | 82.5% | 85% | 90% | 90% | 67.5% | 65% | 85% |
| Mud, steady speed error | 25.3% | 26.8% | 31.4% | 29.9% | 38.4% | 41.3% | 7.3% |
| Mud, cost of transport on paths | 1.79 | 1.85 | 1.93 | 1.90 | 2.00 | 2.48 | 1.25 |
| Mud, paths finished | 90% | 80% | 80% | 82.5% | 70% | 30% | 90% |

- No arm moves cost of transport or speed error toward the specialist at any budget; the two arms that change the
  whole module or actor get clearly worse first and have not recovered at 192,000 steps.
- The small arms cost little on rough tiles (falls 0.2% → about 1%).
- L's control runs with a frozen controller under the same action noise reach the same training reward as the
  learned arms: PPO finds no improvement of its own objective in this budget.
- The small parameterizations are not powerless: hand-set latent offsets change behaviour, and on ice one of them
  (latent axis 5 at −1.0) brings arena falls to 3 to 5% against 34 to 42% for the unchanged controller on the final
  eval seeds. The learners did not find it from 192,000 steps.
- Three copies of the same controller scored 78 to 92% paths finished on snow, so the path test cannot separate arms
  closer than about 10 points.
- Still open in L at the time of writing: final evals on seeds 8201 and 8202, the three-seed repeatability
  comparison, the pick-one-of-17-offsets arm and the 1,024-robot ceiling runs.

## H3 (track M, provisional): does frozen RMA already get the learned-ground gains?

From M's status at `b222aa3`, on the `nabla-lotf` stack, arena with 20 ms late, noisy ground readings. Targets reached
per episode / falls.

| Ground | Loop's start (random-friction PPO) | Loop, adapted | Frozen RMA | Privileged PPO | Reading |
|---|---|---|---|---|---|
| Corrected ice | 1.70 / 52% | 1.96 / 40% (round 1) | 0.85 / 51% | 1.49 / 60% | RMA does not get the gain: adaptation |
| Mud | 1.15 / 0% | 1.85 / 0% (round 3, 3 runs) | 2.23 / 26% | 2.06 / 16% | RMA reaches more targets but falls; the loop does not fall |
| Deep sand | 2.00 (stored) | 4.25 (stored) | 5.67 and 5.33 (2 of 8 batches) | not in yet | RMA already beats the adapted policy: robustness, if the remaining batches agree |

Still open in M: the remaining sand batches, sand for the privileged PPO and for the reproduced start and round-3
policies, and the loop restarted from the privileged PPO on mud.

## What merits the next training budget

**A budget curve of ground specialization started from RMA, on mud.** K shows a large, repeatable gap on mud (cost
of transport 2.10 → 1.25, speed error 32% → 7%, paths finished 76% → 90%), and L shows that 192,000 real steps of
PPO on a few parameters, or on the whole actor with an anchor, do not start to close it. The specialists got there
with about 147 million steps (4,096 robots × 24 steps × 1,500 iterations) from a PPO start. Nobody has measured
what lies between: run the specialist recipe from the RMA phase-1 actor (and, for comparison, from the start PPO)
with checkpoints evaluated at 1, 3, 10, 30 and 150 million steps, with the zero-learning-rate control and rough tiles
for what is forgotten. If half the gap needs tens of millions of steps, online adaptation by policy gradient is not
the thesis' case and the work should go to choosing among fixed behaviours (L's hand-set latent offsets on ice) or to
model-based updates (M's loop, which helps on ice where RMA is weak). If a few million suffice, a larger robot count
for a short time is the method.

The strongest negative result so far: on the grounds where a specialist beats RMA most, no update that stays within
minutes of single-digit-robot data improved on frozen RMA.

## Compute

Euler works for this repo (install, Newton, PhysX, training); notes for reuse in [`euler.md`](euler.md). Only the
`rtx_pro_4500_blackwell` nodes were used, because the pinned torch build needs a CUDA 13 driver. Evals start 3 to 5
times slower there than on a lab RTX 4070 Ti, training runs at 47,000 steps per second.
