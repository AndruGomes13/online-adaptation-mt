# Track L status

Updated 2026-12-20 22:00 PST.

## State

- Branch `research/headroom-l`, rebased on K's port commit `a33db3d`.
- Code: `src/oamt/rma/update.py` (`RMAUpdate`, `UpdatePPO`), task `Oamt-Arena-<Ground>-AnymalD-RmaUpdate`,
  launchers in `experiments/headroom/l/`. Unit tests pass on Euler and on CPU.
- Euler: own clone and `.venv` in `/cluster/project/rsl/$USER/oamt-headroom-l` (install 123 s). A 500-iteration
  update run with 16 robots takes 4 to 6 min.

## Running

Updated 2026-12-21 06:40 PST. Euler cap is 2 for the team. K's status says its slot is free, so L holds both:

- Euler 25529953 `hl-fmud` (3 h limit): mud final evals on seeds 8201 and 8202 (second recipe, search, ceiling runs).
- Euler 25529954 `hl-fice` (4 h limit): ice final evals on seeds 8201 and 8202, three learner seeds.
- Kuiper GPU 0 (the lab GPU K and L share; K's status says it is free), tmux `hrl-final`, `~/repos/oamt-headroom-l`
  with its own `.venv`: final evals on seeds 8201 and 8202 for snow (nearly done), then slab.
- Kuiper GPU 0, tmux `hrl-pick` (started 07:35 PST): picks one of 17 fixed latent offsets from the same 192k steps
  (ice, three learner seeds; mud, slab, snow), evals on 8201 and 8202.
- New at 07:30 PST, on the final eval seeds, Kuiper: hand-set offsets picked in the sweep hold up on ice. Latent
  axis 5 at -1.0: falls in the ice arena 3% and 5% against 34% and 42% for the unchanged controller (K's ice
  specialist: 11%), falls on ice paths 0 to 5% against 28%. So 8 numbers can close the ice gap; the learners in this
  track did not find them from 192k steps. Three copies of the same controller score 78 to 92% paths finished on snow:
  the path tests cannot tell arms apart below about 10 points.
- Then the memo `docs/headroom/l.md`.
- `hl-fourth` 25514153 and `hl-mud` 25514298 ended with exit 1: trainings, searches and second-recipe evals all
  finished, but the evals of the ceiling runs never started, because the launcher passed `--iterations 50 150 299`
  and the exporter wants one value per flag. The final evals above cover the ceiling runs at their last checkpoint.
- Finished: `hl-screen` 25475763, `hl-recipes` 25478444, `hl-v2` 25479183, `hl-v2eval` 25481596 (cancelled by L to
  make room, its evals finished in the next job), `hl-third` 25485592 (ceiling runs, learner seeds 8402 and 8403,
  latent sweep on snow and ice paths).
- `hl-sweep` 25475622 shows as cancelled because L cancelled its own job 4 min in, to run the same sweep inside
  `hl-screen` with the three training screens. Nothing was lost.

## Numbers so far (learner seed 8401, eval seed 8101, RMA seed 42; start = frozen RMA student)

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
