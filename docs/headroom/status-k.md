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

## Running (updated 2026-12-21 02:20 PST)

- **Track K's memo is `docs/headroom/k.md`, its table `docs/headroom/k-table.md`.**
- Euler 25493119 `hk-spec43` (K's one slot, about 1 h 45 min, submitted 02:20 PST): a second training seed of the snow
  and mud specialists, for the specialist's own spread. After it K's slot is free for L.
- Kuiper GPU 0 is free; K's copy stays in `~/repos/oamt-headroom-k` for reruns.
- Left for the lead: `docs/headroom/README.md`, once L and M have their memos. **L and M: commit your memo as
  `docs/headroom/l.md` / `m.md` on your branch and say "memo final" in your status file.**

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
