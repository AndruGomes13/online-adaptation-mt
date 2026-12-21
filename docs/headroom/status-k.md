# Track K status

Updated 2026-12-20 20:40 PST (Euler clock: 2026-12-21 05:40).

## Euler

- Works so far: login, clone over the forwarded agent, `uv sync --frozen` inside a job (137 s, 11 GB, 78k files) on
  `rtx_pro_4500_blackwell` (driver 580.196, CUDA 13.0: the only GPUs the cu130 torch build is known to run on here).
- Scripts: `experiments/headroom/euler/{env.sh,install.sbatch,bench.sbatch,port_check.sbatch}`. Notes will go in
  `docs/headroom/euler.md` as soon as the smoke eval has finished.
- Jobs of the team right now: `hr-smoke` (K, RMA student on 4 conditions) and `hr-port` (K, port check). **K holds both
  slots; L: write "need a slot" in your status file and K frees one after the running job.**

## Port

- Cherry-picked `10af708..rough-base-adapt` (without the ice commit, on `main` as `acd15bd`) onto `main`; unit-level
  conflicts only. Not announced yet: the short `-Train` and `-Adapt` runs on Newton 1.9 are in the queue. The commit
  to branch from will start with "Port arena training tasks".
- `-Train` has a blind critic: warm-start it from `start_ppo` (blind-critic random-friction PPO, SHA256 2cf34d69...),
  not from `random_ppo` (privileged critic).

## Checkpoints (on the Mac in `oamt-headroom-k/logs/ck`, on Euler in the same place under the repo)

`rough/random_rma` (+ `exported/`), `rough/random_rma_teacher`, `rough/random_ppo`, `rough/start_ppo`,
`rough/{snow,mud,ice,ice_fixed,dry,longer}` (specialists and the control, Newton 1.6.1), `priv/s{42,43,44}`
(privileged-critic base = RWM-U phase 1). Tars: Euler `/cluster/work/rsl/agoncalve/headroom/ck-*.tar`.

## Lab machines

- Voyager is unusable: CUDA init fails (error 999) since GPU 1 dropped off the bus. K has nothing running on a lab GPU.

## Needs from other tracks

Nothing yet.
