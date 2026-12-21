# Track K status

Updated 2026-12-20 20:40 PST (Euler clock: 2026-12-21 05:40).

## Euler

- **Usable. Read `docs/headroom/euler.md`** (`git show research/headroom-k:docs/headroom/euler.md`): install, job
  scripts, the restriction to `rtx_pro_4500_blackwell`, wall times. Newton and PhysX both run.
- **Slots: the cap is now 3 jobs for the team (running plus pending): K two, L one.** K may use the third while L's
  is free; L, write "need a slot" here if K is in your way and K frees it after its running job.
- K's jobs: see "Running" below.

## Port

- **Done: branch from `a33db3d` ("Port arena training tasks to main (Newton 1.9)").** Checked on Euler: unit tests,
  20 iterations of `Oamt-Arena-Snow-AnymalD-Train` (4096 robots) and of `-Adapt` (16 robots).
- `-Train` has a blind critic: warm-start it from `start_ppo` (blind-critic random-friction PPO, SHA256 2cf34d69...),
  not from `random_ppo` (privileged critic).
- `-Adapt` uses `MBPOPPO` and the world-model base (`priv/s42`); the RMA student needs its own runner config (L).
- Not rechecked after the last loader fix on a GPU: `tests/test_rwm.py` (running on Kuiper now).

## Running

- Kuiper GPU 0 (the lab GPU K and L share): K's smoke comparison, a few minutes. Free after that.

## Checkpoints (on the Mac in `oamt-headroom-k/logs/ck`, on Euler in the same place under the repo)

`rough/random_rma` (+ `exported/`), `rough/random_rma_teacher`, `rough/random_ppo`, `rough/start_ppo`,
`rough/{snow,mud,ice,ice_fixed,dry,longer}` (specialists and the control, Newton 1.6.1), `priv/s{42,43,44}`
(privileged-critic base = RWM-U phase 1). Tars: Euler `/cluster/work/rsl/agoncalve/headroom/ck-*.tar`.

## Lab machines

- Voyager is unusable: CUDA init fails (error 999) since GPU 1 dropped off the bus. K has nothing running on a lab GPU.

## Needs from other tracks

Nothing yet.
