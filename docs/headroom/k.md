# Track K: where a ground specialist beats frozen RMA

**Question.** On which grounds, and on which metric, does a policy tuned for that ground beat frozen RMA by more than
RMA's own run-to-run spread?

**Answer.** On snow, mud and the dry slab the specialist is clearly better, mostly in cost of transport and speed
tracking: H1 holds there. On mud it also finishes more paths (90% against 75%). On ice and on the slippery slabs the
recipe does not produce a better policy: the ice specialist only falls less, and RMA finishes more paths, tracks
better and walks cheaper.

**Follow-up of 21 Dec (this revision).** RMA seed 42 and the `longer` control were retrained on the current stack, so
the three RMA seeds are now matched. No verdict on snow, mud or the dry slab changed. On ice the old seed 42 was an
outlier in cost of transport, and with it replaced the rows where RMA beats the ice specialist became real
(paths finished, cost of transport). Rerunning evaluations on a second host showed that fall and completion rates on
the Newton grounds move by up to 15 points for the same policy and eval seed, so only rate gaps larger than that are
read as real (section "Evaluation noise between hosts").

All ANYmal-D, on `research/headroom-k` (`main` at 1646e36 plus the ported arena tasks: Newton 1.9.0, Isaac Lab main
43559e4). Every actor reads the simulator's base velocity.

## Result

Three RMA seeds (42, 43, 44, all trained on this stack), two eval seeds (8201, 8202) pooled. "Specialist" is
the blind-critic random-friction PPO trained 1,500 more iterations on that ground: two training seeds (42, 43) on
snow and mud, shown as mean [min, max], one elsewhere. A gap is real
when it is larger than the range of the three RMA seeds. Full table with privileged PPO, the start PPO, foot slip and
the old-stack seed 42 in its own column: [`k-table.md`](k-table.md).

| Ground | Test | Metric | RMA mean [min, max] | Old-stack seed 42 | Specialist | Gap | Real? |
|---|---|---|---|---|---|---|---|
| Snow | paths | finished | 80% [78, 84] | 89% | 85% [84, 86] | +5 | no |
| Snow | paths | speed error | 0.231 [0.221, 0.242] m/s | 0.198 | 0.160 [0.156, 0.163] | −0.071 | yes |
| Snow | paths | cost of transport | 1.55 [1.52, 1.59] | 1.42 | 1.13 [1.11, 1.15] | −0.42 | yes |
| Snow | tracking | steady speed error | 18.6% [15.4, 20.3] | 12.8% | 6.0% [5.8, 6.2] | −12.6 | yes |
| Snow | tracking | cost of transport | 1.40 [1.37, 1.46] | 1.31 | 1.00 [0.98, 1.01] | −0.41 | yes |
| Mud | paths | finished | 75% [73, 79] | 84% | 90% [89, 91] | +15 | yes |
| Mud | paths | speed error | 0.300 [0.250, 0.336] m/s | 0.254 | 0.151 [0.144, 0.158] | −0.149 | yes |
| Mud | paths | cost of transport | 2.11 [1.85, 2.24] | 1.82 | 1.25 [1.25, 1.26] | −0.86 | yes |
| Mud | tracking | steady speed error | 33.5% [30.6, 38.2] | 27.2% | 7.3% [6.9, 7.7] | −26.2 | yes |
| Mud | tracking | cost of transport | 1.83 [1.69, 1.96] | 1.65 | 1.15 [1.12, 1.17] | −0.68 | yes |
| Dry slab 0.8, PhysX | tracking | steady speed error | 8.0% [7.1, 9.4] | 7.4% | 3.6% | −4.4 | yes |
| Dry slab 0.8, PhysX | tracking | cost of transport | 0.69 [0.63, 0.74] | 0.70 | 0.48 | −0.21 | yes |
| Slab 0.3, PhysX | tracking | steady speed error | 8.5% [7.8, 9.9] | 6.5% | 20.0% | +11.5 | RMA better |
| Slab 0.3, Newton | tracking | cost of transport | 0.88 [0.87, 0.89] | 0.90 | 1.09 | +0.21 | RMA better |
| Slab 0.1, PhysX | tracking | steady speed error | 36.2% [32.5, 40.7] | 45.9% | 55.2% | +19.0 | RMA better |
| Ice | arena | falls | 44.3% [31, 56] | 38.3% | 10.9% | −33.3 | yes |
| Ice | paths | finished | 58% [51, 69] | 43% | 34% | −24 | RMA better (was "no") |
| Ice | paths | cost of transport | 1.69 [1.63, 1.73] | 2.58 | 2.38 | +0.69 | RMA better (was "no") |
| Ice | tracking | steady speed error | 39.0% [37.8, 40.7] | 44.5% | 48.7% | +9.7 | RMA better |
| Ice | tracking | cost of transport | 1.89 [1.85, 1.92] | 2.07 | 2.46 | +0.57 | RMA better |

**What retraining seed 42 moved.** The old-stack seed 42 was the best of the three on snow and mud (it sits outside
the new range on 9 of the 10 snow and mud rows above, always on the better side) and the worst on ice in cost of
transport and tracking. The retrained seed 42 lies with seeds 43 and 44. So RMA's means moved slightly away from the
specialists on snow and mud (cost of transport on snow paths 1.52 to 1.55, steady speed error 17.7% to 18.6%), its
ranges narrowed, and every snow, mud and dry-slab verdict stands. On ice two rows changed from "no" to "RMA
better". Track L's learned arms on RMA seed 42 started from the old-stack file, the strongest of the four RMA
students on snow and mud.

Falls on snow and mud differ little: in the arena 9% and 8% for RMA against 5% and 4% for the specialists, and on
the snow paths 12% against 6%. All of these are inside the evaluation noise between hosts (below).

What this means for the other tracks:

- **Targets for L: snow and mud first, then the dry slab.** There the specialist's numbers above are the ceiling to
  close: cost of transport lower by a quarter to 40%, and steady speed error cut to a third or a quarter.
- **Ice is not a usable target.** No specialist number there is better than RMA except falls, and RMA's seeds differ
  by 18 points of paths finished and 24 points of arena falls.

Other findings from the same evals:

- **RMA's edge over privileged PPO holds over three seeds each on rough tiles, snow and mud**: speed error on the
  tiles 0.111 [0.110, 0.113] against 0.122 [0.120, 0.125] m/s; paths finished on snow 80% against 44% [34, 51], on mud
  75% against 35% [29, 39]. Earlier single-seed numbers gave the privileged PPO 99 to 100% on the strips; on the arena
  paths it is far behind. The privileged PPO seeds are the old-stack checkpoints (PhysX training); they were not
  retrained.
- **On ice the order flips**: privileged PPO finishes 80% [73, 95] of the paths against RMA's 58% [51, 69], with 13%
  falls against 37%.
- **RMA's seed spread is small where it matters for H1 and large on ice.** Across the three matched seeds cost of
  transport spans 0.07 on the snow paths and 0.39 on the mud paths, and paths finished 6 points on both; on ice
  paths finished span 18 points and arena falls 24.

## Controls

- **Same extra iterations on its own task** (`longer`: the start PPO trained 1,500 more iterations on rough tiles
  with random friction, PhysX, blind critic, fresh optimizer; retrained on this stack in the follow-up, Euler job
  25567495). It does not get the specialists' cost of transport or tracking: snow paths 2.22 against 2.62 for the
  start and 1.13 for the specialist, mud 2.93 against 3.15 and 1.25, dry slab 1.40 against 1.21 and 0.48; steady
  speed error on snow 20% against 32% and 6%, on mud 45% against 58% and 7%. **It does finish paths**: 99% on snow
  with no falls (start 75%, specialist 85%, RMA 80%) and 75% on mud (start 54%, specialist 90%). So path completion
  on snow is not something the specialist recipe adds, which fits H1's reading that the gap is in energy and
  tracking; the mud completion gap to the specialist remains. The old-stack `longer` (kept in `k-table.md`) gave
  84% and 50%, 2.45 and 3.36: the completion result depends on the run, the cost result does not. It falls 5% on
  the Newton tiles (0.2% on PhysX; old one 10%).
- **A specialist of another ground.** The dry-slab specialist on snow and mud finishes 0% of the paths and walks 0.2 m
  per arena episode. The snow and mud gains are tuning to that ground, not to flat ground or to Newton.
- **What the specialists forget** (falls on PhysX rough tiles; RMA 0.7%, start PPO 0.2%): snow 9%, mud 13%, ice 2%,
  slab 0.3 14%, dry slab 55%.
- **Old against new stack.** The specialists trained on Newton 1.6.1 on 2026-12-17 score close to the retrained ones
  on snow, mud and the dry slab (snow paths cost of transport 0.99 old, 1.15 new; mud 1.16 and 1.25; dry slab 0.44
  and 0.48), so the gap does not depend on the retraining.
- **Each eval seed alone gives the same verdicts** for the rows marked real above (checked before the follow-up,
  with the old-stack RMA seed 42 and the seed-42 specialists), except the mud paths finished on eval seed 8202 (specialist 88%, RMA seeds 70 to 85%).
- **A second specialist seed** (43, snow and mud) lands within 0.02 of the first in cost of transport and within
  1 point in steady speed error, so the specialist's own spread is far smaller than the gaps.
- **Simulator.** Slab conclusions at 0.8, 0.3 and 0.1 are from PhysX, as the protocol asks. The slab 0.3 specialist
  trained on Newton, whose sliding contact is a compromise at 0.2 to 0.4, and is also worse than RMA on Newton's own
  0.3 slab in cost of transport (1.09 against 0.88), though it tracks speed better there (6% against 14% [13.5, 15.0]).

## Strongest competing explanation

The specialist differs from RMA in more than the ground: it was trained in the arena itself, on Newton, with the
arena's own reward changes (joint-acceleration penalty reduced tenfold, from -2.5e-7 to -2.5e-8 in the resolved configs, fall penalty 200), while RMA trained on
rough PhysX terrain. Part of the cost-of-transport gap could come from that reward change and not from the ground.
The dry-slab specialist argues against a pure reward effect for snow and mud (it shares the reward and cannot walk
there), but nothing here separates "the ground" from "the ground under this reward". **Settled since by the other session** (`outputs/headroom-next/REPORT.md` in the main checkout, section "Matched
specialists and mixed training"): specialists retrained in the same arena with RMA's phase-1 reward (checked equal on
10,240 states) keep the gaps, with path cost of transport 1.15 on snow and 1.25 on mud against RMA's 1.52 and 2.10 and
speed error 0.168 and 0.147 m/s against 0.223 and 0.301. So the reward change does not explain the snow and mud gaps.
Simulator and architecture still differ between the specialist and RMA. That session also trained one policy on snow
and mud in alternation: it is no replacement for RMA (10 to 17% falls on the Newton tiles).

## Evaluation noise between hosts

The table's evaluations ran on Kuiper (RTX 4070 Ti), the follow-up's on Euler (RTX PRO 4500). To see what that does,
RMA seeds 43 and 44 were evaluated again on Euler on every condition and both eval seeds (job 25593862).

- **PhysX conditions repeat**: slabs and tiles agree to the last shown digit on almost every row.
- **Newton rates do not**: the same policy and eval seed gives other fall and completion counts. Largest
  differences, both eval seeds pooled: mud paths falls 6% on Kuiper and 18% on Euler (seed 43), ice arena falls 31%
  and 46% (seed 44), snow paths falls 14% and 5% (seed 44), mud paths finished 73% and 64% (seed 43).
- **Cost of transport and speed error are stable**: at most 0.12 and 0.02 m/s apart on any Newton row (steady
  speed error: at most 4 points of the command).
- With all three RMA seeds taken from Euler, no cost-of-transport or speed-error verdict changes. Five fall or
  completion verdicts flip, all with gaps under 7 points (snow paths falls and finished, snow arena falls, mud
  tracking falls, slab 0.3 on Newton falls). The mud paths finished (+15, or +20 on Euler), ice arena falls (−33) and
  ice paths finished (−24) verdicts hold on both.

So fall and completion gaps under about 15 points on the Newton grounds are not evidence either way, whatever the
"Real?" column of `k-table.md` says for them. Track L found the same size between identical controllers.

## Not done

- The privileged PPO seeds and the start PPO are the old-stack checkpoints; only RMA and `longer` were retrained.
- One specialist seed on ice and the slabs.
- The table mixes hosts: RMA seed 42 and `longer` were evaluated on Euler, everything else on Kuiper (see above).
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
| Follow-up: `longer` and RMA seed 42 retrained, then evaluated | Euler 25567495, RTX PRO 4500 (3 h 20) | db7aaaf | `run.sbatch experiments/headroom/k/followup.sh` | train 42; eval 8201, 8202 | Euler `logs/rsl_rl/*/*_{longer_n19,rma_s42_p1,rma_s42_p2}`, `logs/ck/rma/s42`, `logs/ck/rough/longer_n19`, work `k-followup.tar`; Mac `logs/ck/rma/s42`, `logs/ck/rough/longer_n19` |
| Follow-up: RMA seeds 43 and 44 again, on Euler | Euler 25593862, RTX PRO 4500 (41 min) | 11e27c9 | `run.sbatch experiments/headroom/k/evals.sh` | eval 8201, 8202 | work `k-followup-results.tar`; Mac `logs/euler-followup2` (112 files, the 4 smoke files included) |
| Table | Mac | – | `uv run experiments/headroom/k/table.py logs/kuiper-results/benchmark/v3 logs/euler-followup2/logs/benchmark/v3 --out docs/headroom/k-table.md` | – | `docs/headroom/k-table.md` |

The Slurm state of 25478537 is FAILED although all five trainings exited 0: the archive step at the end of each
looked for `model_2998.pt`, and on this stack a run loaded from `model_1499.pt` ends at `model_2999.pt`. The script
is fixed and the archive was made by hand. No training log contains a contact-buffer overflow.

A first follow-up job (25567312) failed after 80 s: the override that should have kept the critic blind was read as
a string. The control now has its own task, `Oamt-Bench-Rough-RandFriction-Blind-AnymalD`. The retrained RMA seed 42
has latent R² 0.63 to 0.65 at the end of phase 2 (seeds 43 and 44: 0.645); SHA256 of its exported student c70dfa20...,
of `model_999.pt` 96082394..., of `longer` 8de147ee.... No training log of the follow-up contains an overflow.

Checkpoints used, with the first 8 hex digits of their SHA256, are in the result file names
(`<method>-s<seed>-<hash>-e<eval seed>.json`) and in `experiments/headroom/manifests/k.yaml` and `k-followup.yaml`.
