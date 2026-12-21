# Track K: where a ground specialist beats frozen RMA

**Question.** On which grounds, and on which metric, does a policy tuned for that ground beat frozen RMA by more than
RMA's own run-to-run spread?

**Answer.** On snow, mud and the dry slab the specialist is clearly better, mostly in cost of transport and speed
tracking: H1 holds there. On mud it also finishes more paths (90% against 76%). On ice and on the slippery slabs the recipe does not
produce a better policy at all: the ice specialist only falls less, and RMA tracks better and walks cheaper.

All ANYmal-D, on `research/headroom-k` (`main` at 1646e36 plus the ported arena tasks: Newton 1.9.0, Isaac Lab main
43559e4). Every actor reads the simulator's base velocity.

## Result

Three RMA seeds (42 from the old stack, 43 and 44 trained here), two eval seeds (8201, 8202) pooled. "Specialist" is
the blind-critic random-friction PPO trained 1,500 more iterations on that ground: two training seeds (42, 43) on
snow and mud, shown as mean [min, max], one elsewhere. A gap is real
when it is larger than the range of the three RMA seeds. Full table with privileged PPO, the start PPO and foot slip:
[`k-table.md`](k-table.md).

| Ground | Test | Metric | RMA mean [min, max] | Specialist | Gap | Real? |
|---|---|---|---|---|---|---|
| Snow | paths | finished | 83% [78, 89] | 85% [84, 86] | +2 | no |
| Snow | paths | speed error | 0.223 [0.198, 0.242] m/s | 0.160 [0.156, 0.163] | −0.063 | yes |
| Snow | paths | cost of transport | 1.52 [1.42, 1.59] | 1.13 [1.11, 1.15] | −0.39 | yes |
| Snow | tracking | steady speed error | 17.7% [12.8, 20.3] | 6.0% [5.8, 6.2] | −11.7 | yes |
| Snow | tracking | cost of transport | 1.38 [1.31, 1.46] | 1.00 [0.98, 1.01] | −0.39 | yes |
| Mud | paths | finished | 76% [73, 84] | 90% [89, 91] | +14 | yes |
| Mud | paths | speed error | 0.301 [0.254, 0.336] m/s | 0.151 [0.144, 0.158] | −0.150 | yes |
| Mud | paths | cost of transport | 2.10 [1.82, 2.24] | 1.25 [1.25, 1.26] | −0.85 | yes |
| Mud | tracking | steady speed error | 32.0% [27.2, 38.2] | 7.3% [6.9, 7.7] | −24.7 | yes |
| Mud | tracking | cost of transport | 1.82 [1.65, 1.96] | 1.15 [1.12, 1.17] | −0.67 | yes |
| Dry slab 0.8, PhysX | tracking | steady speed error | 7.3% [7.1, 7.5] | 3.6% | −3.7 | yes |
| Dry slab 0.8, PhysX | tracking | cost of transport | 0.67 [0.63, 0.70] | 0.48 | −0.19 | yes |
| Slab 0.3, PhysX | tracking | steady speed error | 7.4% [6.5, 7.9] | 20.0% | +12.7 | RMA better |
| Slab 0.3, Newton | tracking | cost of transport | 0.88 [0.87, 0.90] | 1.09 | +0.21 | RMA better |
| Slab 0.1, PhysX | tracking | steady speed error | 38.0% [32.5, 45.9] | 55.2% | +17.2 | RMA better |
| Ice | arena | falls | 38.5% [31, 46] | 10.9% | −27.6 | yes |
| Ice | paths | finished | 55% [43, 69] | 34% | −21 | no (RMA's range is 26 points) |
| Ice | tracking | steady speed error | 40.3% [37.8, 44.5] | 48.7% | +8.4 | RMA better |
| Ice | tracking | cost of transport | 1.94 [1.85, 2.07] | 2.46 | +0.52 | RMA better |

Falls on snow and mud differ little: in the arena 9% for RMA on both against 5% and 4% for the specialists, inside
RMA's range; on the snow paths the specialists fall less (6% against 12% [9, 14]).

What this means for the other tracks:

- **Targets for L: snow and mud first, then the dry slab.** There the specialist's numbers above are the ceiling to
  close: cost of transport lower by a quarter to 40%, and steady speed error cut to a third or a quarter.
- **Ice is not a usable target.** No specialist number there is better than RMA except falls, and RMA's seeds differ
  by 26 points of paths finished.

Other findings from the same evals:

- **RMA's edge over privileged PPO holds over three seeds each on rough tiles, snow and mud**: speed error on the
  tiles 0.111 [0.110, 0.112] against 0.122 [0.120, 0.125] m/s; paths finished on snow 83% against 44% [34, 51], on mud
  76% against 35% [29, 39]. Earlier single-seed numbers gave the privileged PPO 99 to 100% on the strips; on the arena
  paths it is far behind.
- **On ice the order flips**: privileged PPO finishes 80% [73, 95] of the paths against RMA's 55% [43, 69], with 13%
  falls against 30%. The two ranges barely separate (73 against 69).
- **RMA's seed spread is small where it matters for H1 and large on ice.** Across the three seeds cost of transport spans 0.17 on
  the snow paths and 0.42 on the mud paths, and paths finished 11 points on both; on ice paths finished span 26 points.

## Controls

- **Same extra iterations on its own task** (`longer`: the start PPO trained 1,500 more iterations on rough ground):
  snow paths cost of transport 2.45 against 2.62 for the start and 1.15 for the specialist; mud 3.36 against 3.15
  and 1.25. So the specialists' gain is not from training longer. This checkpoint is the old-stack one from
  2026-12-17, not retrained here; it falls 10% on the Newton tiles (0.2% on PhysX).
- **A specialist of another ground.** The dry-slab specialist on snow and mud finishes 0% of the paths and walks 0.2 m
  per arena episode. The snow and mud gains are tuning to that ground, not to flat ground or to Newton.
- **What the specialists forget** (falls on PhysX rough tiles; RMA 0.7%, start PPO 0.2%): snow 9%, mud 13%, ice 2%,
  slab 0.3 14%, dry slab 55%.
- **Old against new stack.** The specialists trained on Newton 1.6.1 on 2026-12-17 score close to the retrained ones
  on snow, mud and the dry slab (snow paths cost of transport 0.99 old, 1.15 new; mud 1.16 and 1.25; dry slab 0.44
  and 0.48), so the gap does not depend on the retraining.
- **Each eval seed alone gives the same verdicts** for the rows marked real above (checked with the seed-42
  specialists), except the mud paths finished on eval seed 8202 (specialist 88%, RMA seeds 70 to 85%).
- **A second specialist seed** (43, snow and mud) lands within 0.02 of the first in cost of transport and within
  1 point in steady speed error, so the specialist's own spread is far smaller than the gaps.
- **Simulator.** Slab conclusions at 0.8, 0.3 and 0.1 are from PhysX, as the protocol asks. The slab 0.3 specialist
  trained on Newton, whose sliding contact is a compromise at 0.2 to 0.4, and is also worse than RMA on Newton's own
  0.3 slab in cost of transport (1.09 against 0.88), though it tracks speed better there (6% against 12%, within RMA's
  range of 8 to 15).

## Strongest competing explanation

The specialist differs from RMA in more than the ground: it was trained in the arena itself, on Newton, with the
arena's own reward changes (joint-acceleration penalty reduced tenfold, from -2.5e-7 to -2.5e-8 in the resolved configs, fall penalty 200), while RMA trained on
rough PhysX terrain. Part of the cost-of-transport gap could come from that reward change and not from the ground.
The dry-slab specialist argues against a pure reward effect for snow and mud (it shares the reward and cannot walk
there), but nothing here separates "the ground" from "the ground under this reward". A specialist trained with
RMA's exact reward on snow would settle it; it was not run. One more limit: RMA seed 42 was trained on the old stack, seeds 43 and 44 on this one
(seed 42 is inside the other two's range on most rows and the worst on ice).

## Not done

- No retrained control (`longer`) on the current stack; the old one was reused.
- One specialist seed on ice and the slabs.
- Strips, gravel, G1 and sand were skipped as the brief says.

## Jobs

Revision is the commit of `research/headroom-k` checked out when the process started. Source code under `src/` is
the same from a33db3d on; later commits change scripts, manifests and docs.

| What | Host, GPU | Revision | Command | Seeds | Output |
|---|---|---|---|---|---|
| Install | Euler 25474215, RTX PRO 4500 | 276d6ec | `sbatch experiments/headroom/euler/install.sbatch` | – | `.venv` in `/cluster/project/rsl/agoncalve/oamt-headroom-k` |
| Smoke eval | Euler 25474554, RTX PRO 4500 | bef636c (slab: 8c7a140) | `bench.sbatch experiments/headroom/manifests/smoke.yaml 8101 tiles_newton tiles_physx paths_snow friction_0.8` | eval 8101 | Euler `logs/benchmark/v3`, work `benchmark-smoke.tar`; Mac `logs/euler-results` |
| Same on a lab machine | Kuiper, RTX 4070 Ti | a33db3d | `experiments/benchmark/run.py experiments/headroom/manifests/smoke.yaml --only <condition> --seed 8101` | eval 8101 | Kuiper `~/repos/oamt-headroom-k/logs/benchmark/v3` |
| Port check | Euler 25475402, RTX PRO 4500 | 8c7a140 | `sbatch experiments/headroom/euler/port_check.sbatch Snow` | train 8401 | Euler `logs/euler/port_*_Snow.txt` |
| RMA seed 43, both phases | Euler 25475742, RTX PRO 4500 | 3f44ed9 | `run.sbatch experiments/headroom/k/rma_seed.sh 43` | train 43 | Euler `logs/rsl_rl/anymal_d_bench_rough_rand_friction_rma{,_adapt}/*_rma_s43_p{1,2}`, work `rma_s43.tar`; Mac `logs/ck/rma/s43` |
| RMA seed 44, both phases | Euler 25475743, RTX PRO 4500 | 3f44ed9 | `run.sbatch experiments/headroom/k/rma_seed.sh 44` | train 44 | same with `s44` |
| Specialists, seed 43: snow, mud | Euler 25493119, RTX PRO 4500 | a18e26c | `sbatch --export=ALL,SEED=43 run.sbatch experiments/headroom/k/specialists.sh snow mud` | train 43 | Euler `logs/rsl_rl/anymal_d_arena/*_spec_{snow,mud}_s43`, work `spec_{snow,mud}_s43.tar`; Mac `logs/ck/spec/{snow,mud}_s43` |
| Specialists: ice, snow, mud, slab 0.8, slab 0.3 | Euler 25478537, RTX PRO 4500 | fd1e648, from mud on 6c8dd26 | `run.sbatch experiments/headroom/k/specialists.sh ice snow mud slab_0.8 slab_0.3` | train 42 | Euler `logs/rsl_rl/anymal_d_arena/*_spec_<name>`, work `specialists-newton19.tar`; Mac `logs/ck/spec/<name>` |
| The suite, all policies | Kuiper GPU 0, RTX 4070 Ti | 0edec99 to the branch head | `experiments/benchmark/run.py experiments/headroom/manifests/k.yaml --seed <seed>` | eval 8201, 8202 | Kuiper `~/repos/oamt-headroom-k/logs/benchmark/v3` (444 files, 4 of them the smoke eval); Mac `oamt-headroom-k/logs/kuiper-results` |
| Table | Mac | – | `uv run experiments/headroom/k/table.py logs/kuiper-results/benchmark/v3 --out docs/headroom/k-table.md` | – | `docs/headroom/k-table.md` |

The Slurm state of 25478537 is FAILED although all five trainings exited 0: the archive step at the end of each
looked for `model_2998.pt`, and on this stack a run loaded from `model_1499.pt` ends at `model_2999.pt`. The script
is fixed and the archive was made by hand. No training log contains a contact-buffer overflow.

Checkpoints used, with the first 8 hex digits of their SHA256, are in the result file names
(`<method>-s<seed>-<hash>-e<eval seed>.json`) and in `experiments/headroom/manifests/k.yaml`.
