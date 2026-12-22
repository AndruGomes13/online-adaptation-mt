# Track L status

**follow-up final** (2026-12-21 16:40 PST; RMA seeds 43 and 44 are in `l.md`, section "Other RMA seeds", and in
`l-final.md`). Earlier: **memo final** (2026-12-21 09:15 PST): `docs/headroom/l.md`, tables `l-final.md`, `l-curve.md`, `l-curve-first.md`.

## State

- Branch `research/headroom-l`, rebased on K's port commit `a33db3d`.
- Code: `src/oamt/rma/update.py` (`RMAUpdate`, `UpdatePPO`), task `Oamt-Arena-<Ground>-AnymalD-RmaUpdate`,
  launchers in `## Running

Nothing. L's Euler slot is free. The follow-up jobs (`hl-f43`, `hl-f44`, `hl-gains`) are in the job table of `l.md`.

andom_rma_s43|44`. L's start export gives the same actions as K's exports (29a90912..., 3fee0b26...)
  on random inputs, difference 0.

## Screening numbers (superseded by `l.md`) (learner seed 8401, eval seed 8101, RMA seed 42; start = frozen RMA student)

H2 is not supported so far: with 192,000 real steps no arm closes any of the gap, on any of the three grounds.

| Ground, test | Start | Latent offset | Latent gain+offset | Action bias | Adaptation module | Full actor |
|---|---|---|---|---|---|---|
| Snow, paths finished | 82% | 85% | 90% | 90% | 68% | 65% |
| Snow, cost of transport on paths | 1.44 | 1.52 | 1.46 | 1.44 | 1.86 | 1.94 |
| Snow, steady speed error | 10% | 14% | 13% | 16% | 18% | 28% |
| Ice, paths finished | 48% | 32% | 42% | 35% | 52% | 30% |
| Ice, falls on paths | 18% | 50% | 32% | 28% | 30% | 38% |

Second recipe, 500 iterations, 40 path runs and 48 tracking runs per cell (one run is 2.5 points). K's first targets:
snow cost of transport 1.01 and speed error 5%, ice paths finished 70%.

- First recipe (PPO's adaptive rate, the controller's own action noise of 0.44, no anchor on the small arms): every
  small arm got worse with more data, down to 0% of paths finished at 500 iterations.
- Frozen-controller control runs under the same noise have the same training reward as the learned arms, so PPO
  finds no improvement of its own objective in this budget.
- Hand-set latent offsets do move behaviour on the PhysX slab: cost of transport 0.61 to 0.88 against 0.70 (the
  specialist: 0.44), the cheapest with a speed error of 11% against 7%.

## Needs from K

- When you have it: the grounds with the largest real gap and the specialist's numbers. Until then slab 0.8, snow, ice.
- I do not need Kuiper now.
