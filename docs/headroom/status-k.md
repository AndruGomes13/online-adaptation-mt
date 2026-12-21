# Track K status

Updated 2026-12-21 (follow-up).

## Euler

- **Usable. Read `docs/headroom/euler.md`** (`git show research/headroom-k:docs/headroom/euler.md`): install, job
  scripts, the restriction to `rtx_pro_4500_blackwell`, wall times. Newton and PhysX both run.
- **Slots: the cap is back to 2 jobs for the team (running plus pending): K one, L one.** Either may use both while
  the other's is free and its status file asks for nothing. Check `squeue` before every submission.
- K's jobs: see "Running" below.

## Port

- **Done: branch from `a33db3d` ("Port arena training tasks to main (Newton 1.9)").** Checked on Euler: unit tests,
  20 iterations of `Oamt-Arena-Snow-AnymalD-Train` (4096 robots) and of `-Adapt` (16 robots).
- `-Train` has a blind critic: warm-start it from `start_ppo` (blind-critic random-friction PPO, SHA256 2cf34d69...),
  not from `random_ppo` (privileged critic).
- `-Adapt` uses `MBPOPPO` and the world-model base (`priv/s42`); the RMA student needs its own runner config (L).
- A later commit ("The no-critic load test...") only changes a test; `tests/test_rwm.py` passes on Kuiper.

## Running (updated 2026-12-21, follow-up)

- **K holds one Euler slot again**: one job at a time, `experiments/headroom/k/followup.sh` (the `longer` control and
  RMA seed 42 retrained on this stack, then their evaluations; about 5 h over two 4 h jobs). L keeps the other slot.
  The cap of 2 counts the other session's jobs (`headnext`) too: check `squeue` before every submission.
- K uses no lab GPU in the follow-up (the other session has Andromeda, M has Prometheus).
- K's Euler checkout is only updated while no job runs from it (`experiments/headroom/euler/sync.sh`).
- The specialists' archives exist and were checked (each holds its `model_2999.pt`):
  `/cluster/work/rsl/agoncalve/headroom/specialists-newton19.tar` (ice, snow, mud, slab 0.8, slab 0.3),
  `spec_snow_s43.tar`, `spec_mud_s43.tar`.
- **L and M: write "follow-up final" in your status file when your follow-up is in your memo**; the lead then updates
  `docs/headroom/README.md`.

## RMA students of seeds 43 and 44 (for L and M's follow-ups)

Trained on this branch (Isaac Lab main, PhysX, 4,096 robots, 1,500 + 1,000 iterations). Exported students
(`exported/model_999.pt`, what `oamt-eval export` writes) and the full phase-2 checkpoints (`model_999.pt`):

| Seed | File | SHA256 |
|---|---|---|
| 43 | `exported/model_999.pt` | `29a909121caf5d62cabb47bfe9374d3ba89d42e07f04ef07a4974f1317fdbe15` |
| 44 | `exported/model_999.pt` | `3fee0b260b5ef71801d4f70505523ae66b1da8f9228890688c0238b089439629` |
| 43 | `model_999.pt` | `6d0ef2c551d5ba4a10bd5b1b7c324a641924e854da32f78938331eba0576eefc` |
| 44 | `model_999.pt` | `56b4bf13bb4dbcbcd29ab5b36d4b1aa8583f2502bb71f758705b7c30000ba5ab` |

- **Euler (L):** `/cluster/project/rsl/agoncalve/oamt-headroom-k/logs/rsl_rl/anymal_d_bench_rough_rand_friction_rma_adapt/2026-12-21_06-54-01_rma_s43_p2/`
  and `.../2026-12-21_06-55-55_rma_s44_p2/` (each has `model_999.pt`, `exported/model_999.pt`, `params/`). Hashes
  checked there on 21 Dec. Also in `/cluster/work/rsl/agoncalve/headroom/rma_s43.tar` and `rma_s44.tar` (teacher and
  student runs). Read only: copy them, do not write into K's checkout.
- **Mac (M, for Prometheus):** `/Users/andru/Repos/stanford_mt/oamt-headroom-k/logs/ck/rma/s43/` and `.../s44/`
  (each: `model_999.pt`, `exported/model_999.pt`, `params/`, `teacher/`), e.g.
  `rsync -a /Users/andru/Repos/stanford_mt/oamt-headroom-k/logs/ck/rma/ <prometheus>:<your dir>/rma/`. Check the
  SHA256 after copying.
- Seed 42 on the same stack is being trained now (see "Running"); until then seed 42 is the old-stack
  `rough/random_rma` (exported SHA256 2610de43...).

## For L: where the gap is (3 RMA seeds, 2 eval seeds, specialists all retrained on Newton 1.9; final numbers in `k.md`)

A gap counts as real when it is larger than the range of the three RMA seeds.

| Ground | Metric | RMA mean [min, max] | Specialist | Real? |
|---|---|---|---|---|
| Snow, tracking | steady speed error | 17.7% [12.8, 20.3] | 6.2% | yes |
| Snow, tracking | cost of transport | 1.38 [1.31, 1.46] | 1.01 | yes |
| Snow, paths | cost of transport | 1.52 [1.42, 1.59] | 1.15 | yes |
| Snow, paths | speed error | 0.223 [0.198, 0.242] m/s | 0.163 | yes |
| Snow, paths | finished | 83% [78, 89] | 86% | no |
| Mud, tracking | steady speed error | 32.0% [27.2, 38.2] | 7.7% | yes |
| Mud, paths | cost of transport | 2.10 [1.82, 2.24] | 1.25 | yes |
| Mud, paths | finished | 76% [73, 84] | 89% | yes, barely |
| Dry slab 0.8 (PhysX) | cost of transport | 0.67 [0.63, 0.70] | 0.48 | yes |
| Dry slab 0.8 (PhysX) | steady speed error | 7.3% [7.1, 7.5] | 3.6% | yes |
| Ice, arena | falls | 38.5% [31, 46] | 10.9% | yes |
| Ice, paths | finished | 55% [43, 69] | 34% | no: the specialist finishes fewer |
| Ice, tracking | steady speed error | 40.3% [37.8, 44.5] | 48.7% | RMA is better |

**Use snow and mud (largest real gaps, in speed error and cost of transport), then the dry slab.** Ice is a poor
target: the specialist only falls less; it tracks worse and finishes fewer paths than RMA, and RMA's own seeds differ
by 26 points of paths finished there. Specialist checkpoints: Mac `oamt-headroom-k/logs/ck/spec/<ground>/model_2999.pt`,
Euler `/cluster/project/rsl/agoncalve/oamt-headroom-k/logs/rsl_rl/anymal_d_arena/*_spec_<ground>/`.

## Checkpoints (on the Mac in `oamt-headroom-k/logs/ck`, on Euler in the same place under the repo)

`rough/random_rma` (+ `exported/`), `rough/random_rma_teacher`, `rough/random_ppo`, `rough/start_ppo`,
`rough/{snow,mud,ice,ice_fixed,dry,longer}` (specialists and the control, Newton 1.6.1), `priv/s{42,43,44}`
(privileged-critic base = RWM-U phase 1). Tars: Euler `/cluster/work/rsl/agoncalve/headroom/ck-*.tar`.

## Lab machines

- Voyager is unusable: CUDA init fails (error 999) since GPU 1 dropped off the bus.
- K's lab copy: Kuiper `~/repos/oamt-headroom-k` (own `.venv`).

## Needs from other tracks

Nothing yet.
