# Track K status

Updated 2026-12-20 20:40 PST (Euler clock: 2026-12-21 05:40).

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

## Running (updated 2026-12-20 22:45 PST)

- Euler 25478537 `hk-spec` (K's one slot): specialists on Newton 1.9, in order ice, snow, mud, slab 0.8, slab 0.3,
  about 55 min each; resubmitted after the 4 h limit until all are done.
- Kuiper GPU 0 (the lab GPU K and L share), tmux `hrk-eval` then `hrk-eval2`: the suite for the existing policies and
  the new RMA seeds, eval seeds 8201 and 8202. L: if you need this GPU, say so and K moves the rest to Euler.
- Done: RMA seeds 43 and 44 (Euler jobs 25475742, 25475743; 1 h 37 min each for both phases; phase-2 latent R²
  0.645, as seed 42's). On the Mac in `logs/ck/rma/s{43,44}`, on Euler as `rma_s{43,44}.tar` in work.

## First numbers for L (one RMA seed, one eval seed, old-stack specialists; the table follows)

Specialist minus RMA: snow, cost of transport 1.01 against 1.45 on the paths and steady speed error 5% against 13%;
ice, falls in the arena 2% against 42% and paths finished 70% against 43%. Snow and ice are the right grounds to
start on. Mud and the slab are not in yet.

## Checkpoints (on the Mac in `oamt-headroom-k/logs/ck`, on Euler in the same place under the repo)

`rough/random_rma` (+ `exported/`), `rough/random_rma_teacher`, `rough/random_ppo`, `rough/start_ppo`,
`rough/{snow,mud,ice,ice_fixed,dry,longer}` (specialists and the control, Newton 1.6.1), `priv/s{42,43,44}`
(privileged-critic base = RWM-U phase 1). Tars: Euler `/cluster/work/rsl/agoncalve/headroom/ck-*.tar`.

## Lab machines

- Voyager is unusable: CUDA init fails (error 999) since GPU 1 dropped off the bus.
- K's lab copy: Kuiper `~/repos/oamt-headroom-k` (own `.venv`).

## Needs from other tracks

Nothing yet.
