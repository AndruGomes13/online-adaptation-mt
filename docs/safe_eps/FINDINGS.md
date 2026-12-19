# Safe online adaptation of a robustness budget ε: findings

ANYmal-D, Isaac Lab 3 on PhysX, with Newton for the shifted evaluations. Each policy was trained for 1,500 iterations with 4,096 robots. Branch `safe-eps`; each CSV's header line records its commit. Results are in `logs/res/` of the worktree, with a copy on Voyager in `~/repos/oamt-safe-eps/logs/res_final/`. Figures are in `logs/res/an_*/`.

**ε** is a physical budget: the largest external force on the base is ε × 200 N, about 0.4 of the robot's weight. During training, pushes run within the budget: shoves (0.1–0.3 s), gusts (1–3 s) and straight-down loads (2–6 s), one at a time, each of magnitude U(0.5, 1) × ε × 200 N. In evaluation the push **level** is set separately from the ε the policy reads. Level 1.25 is beyond every budget.

**Policies.** The base task is the benchmark's random-friction rough task with a privileged critic, with Isaac Lab's own velocity pushes removed.

| name | what | training seeds |
|---|---|---|
| conditioned | one policy, ε ~ U(0, 1) redrawn every 4–12 s; the actor reads ε, the critic also the push force | 42, 43 |
| fixed family | five policies at ε = 0, 0.25, 0.5, 0.75, 1 | 42, 43 |
| adversarial | conditioned, but each push at the full level, sideways along the base's sway: a fixed worst-case rule, not a learned RARL adversary | 42 |
| fixed-friction, PhysX / Newton | conditioned, Isaac Lab's fixed 0.8 / 0.6 friction, trained on PhysX or on Newton (MuJoCo-Warp), for sim-to-sim in both directions; plus fixed ε = 0 and ε = 1 trained on Newton | 42 each |
| learned adversary | an MLP choosing each push's direction and magnitude within the budget, trained by evolution strategies against the conditioned policy; the conditioned policy then retrained against it (one RARL-style round) | 42 |

An independent session reviewed the tuner code, the metrics and this write-up, reran parts of it, and contributed the hybrid tuners and the trigger-persistence sweep. Its corrections are included: the ice result, the rank statistics, the binary switch in Workstream 3, the schedule oracle, the bound wording and the sim-to-sim wording. Its data are in `logs/res/peer_checks/`.

## Summary

1. **Novelty (Workstream 0).** B (rare-event-aware ε) is open. A (a conformal tuner on a physical budget) and C (does ε order safety) are partially done. D (probing) is established in control but not for RL locomotion.
2. **Separately trained policies are ordered by ε; one conditioned network barely is.**
   - The five fixed-ε policies rank perfectly by fall rate on 6 of 10 grounds (Spearman −1.0; a perfect rank by chance has p = 1/120) and nearly so on 2 more (−0.9). The second seed reproduces the ε = 0 vs ε = 1 gap.
   - The exception, in both seeds, is slippery PhysX ground (μ 0.2), where ε does not order falls.
   - The earlier claim that the ordering breaks on ice does *not* hold. It came from one unusual ε = 0 training run together with MuJoCo-Warp's sliding-feet artifact. On Kamino the same policies are ordered (z −2.5), and the seed-43 policies are ordered on MuJoCo-Warp too.
   - The single ε-conditioned network compresses the knob in both training seeds. From ε = 0 to 1 its fall rate changes by 1–8 points on the PhysX grounds (up to 25 on Newton ice and snow), against 13–35 points for the fixed ε = 0 vs ε = 1 pair on every ground except slippery.
3. **Conservatism costs energy and top speed, not tracking.** Without any pushes, the ε = 1 policy uses more joint power than the ε = 0 policy in both seeds: +4% to +72% depending on command and seed, most at slow, sideways and turning gaits. Its cost of transport is 0.84–0.97 against 0.53–0.77 at 0.5–1 m/s. At 2 m/s it falls short of the command (tracking error 0.43–0.63 against 0.26–0.33 m/s). Tracking and return at walking speed hide this. The conditioned policy's energy does not change with ε.
4. **Online relaxation pays, with separately trained policies: 10–25% less energy at equal safety.** A tuner that switches between the fixed-ε policies matches fixed ε = 1's falls at a cost of transport of 0.70–0.80, against 0.95–0.98 for the seed-42 ε = 1 policy and 0.85–0.89 for seed 43's.
   - **The best tuner** (from the independent review) is conformal plus a fast, persistent over-force trigger, with probing. It has 0–1 falls in 312 runs per family seed, keeps the conformal bound (observed loss ≤ 1.2%), does not ratchet on false alarms, and with a noisy observer costs about 14% less than a binary switch.
   - A GRAM-like binary switch is as safe and 2–5% cheaper with the ideal sim observer. It has no bound, though (observed loss 14%), it false-tightens about 8 times per false-alarm run, and it loses its edge once the observer is noisy.
   - **When ε does not order safety on a ground, every ε-raising tuner, and the ε_max backstop itself, turns slips into falls.** With the Newton-trained pair on a μ 0.25 segment: 10–15 of 24 falls against 0 for fixed ε = 0. That pair's reversal comes from training on Newton (two seeds), not from the missing friction randomization. A gate on ground friction removes these falls: a friction oracle gives 1–3 of 24, and a learned low-friction detector gives 0 of 24 on unseen eval seeds (one lane geometry).
   - Conformal alone (A) is as cheap in moderate scenarios but falls under rare shoves past the budget (26–40 of 72).
   - The UCB bandit (Zeng & Dixit-like) is the worst (19–20 falls of 72 in hard scenarios).
   - A strong baseline: the conditioned policy run at any fixed ε costs about the same (COT 0.72–0.77) and falls almost as little (0–2 of 96 moderate, 1–4 of 72 rare; 2–9 of 72 hard, against 0 for family plus binary). No tuner improves on it.
5. **Rare events (B).** What prevents falls under shoves past the budget is a fast reaction to an over-budget force, not memory. Binary, the floor and fixed ε = 1 all have 0–1 falls of 72, on the first shove and on later ones. Conformal with or without a floor's memory but no fast trigger falls 27–42 of 72.
   - The floor's memory adds nothing over the binary switch here, and it costs energy: it holds ε at 0.67 against binary's 0.18 (COT 0.80 against 0.70).
   - With a 0.1 s trigger the floor ratchets on false alarms (ε 0.85). With a 0.25 s trigger it does not (ε 0.14, no false tightenings), whereas binary false-tightens about 8 times per run.
   - The CUSUM split adds nothing measurable.
6. **Guarantee (A).** Pooled per cell, the conformal tuners' observed loss stays at or under 4.8% (target 5%) in every scenario. Per robot, the finite-horizon bound holds wherever its precondition holds; 27 of 2,736 robots exceed it, all in cells with forces beyond ε_max. The bound covers observed exceedances, not falls or true force.
7. **Adversarial pushes.** A learned adversary (ES, within the budget) is stronger than a fixed worst-case rule on 4 of 5 grounds. After one RARL-style round of retraining, the retrained policy is exploitable by a fresh adversary: under an adversary trained on it, it falls more than the original does under its own (flat 0.41 vs 0.30 at 80 generations each). Against an adversary trained on the policy itself, ε barely orders safety for either robot. Against the fixed rule: Training against the worst-case push rule gives a knob that works against worst-case pushes: on soft ground at the hard levels, falls go from 0.53 at ε = 0 to 0.16 at ε = 1, against 0.62 → 0.60 for the random-push policy. That policy is slightly worse under random pushes on PhysX (flat 0.15 vs 0.09 falls) and better on Newton snow (0.25 vs 0.44).
8. **Sim-to-sim, both directions.** The ε ordering survives transfer on most grounds both ways. Absolute safety favours the training engine on soft and slippery ground: slippery PhysX 0.51 falls for the PhysX-trained policy against 0.88 for the Newton-trained one; Newton snow 0.20 for the Newton-trained against 0.46.
9. **Probing (D)** relaxes 1.4–2.6× faster for +0.2 points of observed loss. It is feasible, though not tested where energy is measured.
10. **Observer and an Isaac Lab bug.** On PhysX the momentum observer tracks the injected force with correlation 0.99, or 0.91 with 30 N of contact-force noise. On Newton it is badly noisy: 23% of samples exceed 60 N with no force. There a bare trigger switch collapses to ε = 1, while the persistent hybrid keeps about 20% of the energy at 0 falls. Isaac Lab's float32 sensor timestamps skip contact-sensor updates after about 60 s of episode time; the fix is `update_period = 0`.

11. **ε as a friction-randomization range** (the handoff's alternative): separately trained policies are ordered on ice (falls 0.50 → 0.06–0.12) at no energy cost, so there is little to relax. The conditioned policy's knob is inverted on ice in two training seeds (seed 42: falls 0.12 at ε = 0, 0.44–0.50 at ε = 1; seed 43: 1/48 vs 7–8/48; two solvers).

**Bottom line.** The premise holds, but not in the form the handoff proposed. The gain is energy, not safety or tracking. Only a family of separately trained policies has a knob worth tuning. The tuner that works is a conformal level plus a fast, persistent over-force trigger; conformal alone is too slow, and a bare switch has no guarantee and suffers under observer noise. The single conditioned network has no knob to tune, yet run at any fixed ε it is about as cheap as the family under the binary switch and falls almost as little. In a paper, the strongest, best-supported contributions would be the C results (separately trained policies versus a conditioned network, the low-friction exception, the cost of conservatism) and the negative B result (memory adds nothing over a fast trigger).

## Workstream 0: novelty check

Details and the full table: `novelty_check.md`. About 45 searches; every paper not marked "snippet only" was checked on its arXiv page.

| direction | verdict | closest work a reviewer will raise |
|---|---|---|
| A: conformal update on a physical ε, driven by an observer, with a backstop | partially done; the full combination is open | Conformal Decision Theory (Lekeufack et al.); Overman & Bayati 2026 ("start conservative, relax with CDT", for LLM agents); Shi & Jones 2025 (a robust MPC whose disturbance bound adapts from violations); Huang et al. 2023 (conformal switching on a quadruped); Zeng & Dixit 2025 |
| B: rare-event-aware ε dynamics (CUSUM split, a floor that decays with exposure) | open | L-ARC (localized risk control); ARCADE; ETSO (Holzapfel et al.) |
| C: does "larger ε is safer" hold, and survive shift; a critic monotone in ε | partially done | Zeng & Dixit already show non-monotone α orderings, in sim and on a Go2; HORIZON 2026 |
| D: probing below ε to collect evidence | established in control, open for RL locomotion | gatekeeper (ACC 2026), A-SLS 2026, Capone et al. ICML 2025 |

Citation corrections:

- The handoff's Widmer et al. author list is incomplete (Widmer, Kang, Sukhija, Hübotter, Krause, Coros).
- The "Fallback-Safe MPC" paper is titled *Closing the Loop on Runtime Monitors with Fallback-Safe MPC* (Sinha, Schmerling, Pavone).
- Zeng & Dixit train *separate* policies per α, with 3 arms on hardware, not one α-conditioned network.

## Workstream 1: does ε order safety?

**Setup.** `experiments/safe_eps/sweep.py`. Each (policy, ε, level) cell gets 20 robots × 2 episodes of 20 s.

- Commands are Isaac Lab's random velocity commands.
- On rough ground, replica r walks the same tile in every cell, so cells pair by tile.
- **Grounds (PhysX):** flat; Isaac Lab's rough terrain; one soft block (5 × 10³ N/m); slippery (μ = 0.2, below training's 0.3–1.2); heavy (base mass × 1.5, past training's ± 25%).
- **Grounds (Newton, MuJoCo-Warp):** flat; rough; the arenas of foam, ice and snow.

**Tests.**

- **Trend:** a Cochran–Armitage test of falls against ε, stratified by level. The slope is the change in fall rate from ε = 0 to 1.
- **Pairwise:** for every pair ε_i < ε_j at one level, whether ε_j falls more. Paired by tile; exact one-sided McNemar test, with Benjamini–Hochberg correction.

Figures: `trend.png` (headline), `falls_by_level.png`, `tracking_by_level.png`, `falls_heatmap.png`, `pareto.png`. Tables: `summary.md`, `monotonicity.csv`, `monotonicity_pairs.csv`.

### The ordering

**Fixed family (seed 42, five policies).** The unit of replication is the training run, one per ε, so the evidence is the rank of their fall rates over all levels. A per-episode z would overstate it.

| ground | seed 42: fall rate at ε = 0 / 0.25 / 0.5 / 0.75 / 1 | Spearman | seed 43: fall rate | Spearman |
|---|---|---|---|---|
| flat | 0.25 / 0.20 / 0.17 / 0.06 / 0.03 | −1.0 | 0.25 / 0.23 / 0.16 / 0.07 / 0.01 | −1.0 |
| rough | 0.42 / 0.38 / 0.31 / 0.23 / 0.19 | −1.0 | 0.35 / 0.40 / 0.27 / 0.22 / 0.22 | −0.9 |
| soft | 0.28 / 0.26 / 0.20 / 0.08 / 0.06 | −1.0 | 0.24 / 0.30 / 0.20 / 0.12 / 0.10 | −0.9 |
| slippery (μ 0.2) | 0.23 / 0.38 / 0.31 / 0.30 / 0.21 | −0.4 | 0.31 / 0.38 / 0.43 / 0.34 / 0.29 | −0.3 |
| heavy (× 1.5 mass) | 0.17 / 0.17 / 0.10 / 0.02 / 0.03 | −0.9 | 0.18 / 0.18 / 0.11 / 0.05 / 0.02 | −1.0 |
| Newton flat | 0.26 / 0.23 / 0.19 / 0.08 / 0.01 | −1.0 | 0.26 / 0.25 / 0.20 / 0.10 / 0.03 | −1.0 |
| Newton rough | 0.42 / 0.41 / 0.29 / 0.25 / 0.17 | −1.0 | 0.35 / 0.40 / 0.33 / 0.30 / 0.22 | −0.9 |
| Newton foam | 0.49 / 0.52 / 0.39 / 0.34 / 0.28 | −0.9 | 0.53 / 0.54 / 0.35 / 0.35 / 0.27 | −0.9 |
| Newton ice (MuJoCo-Warp) | 0.26 / 0.54 / 0.47 / 0.42 / 0.36 | 0.0 | 0.51 / 0.62 / 0.70 / 0.58 / 0.40 | −0.3 |
| Newton snow | 0.60 / 0.56 / 0.38 / 0.34 / 0.27 | −1.0 | 0.66 / 0.47 / 0.49 / 0.24 / 0.31 | −0.8 |

Both seeds rank at −0.8 to −1.0 on the same 8 grounds and are unordered on the same 2 low-friction ones.

Among the four policies trained *with* pushes, the order is perfect on slippery and on ice as well. Every exception comes from the seed-42 ε = 0 run, which is unusually good on low friction.

- **Second seed (seed 43, all five):** ε = 1 falls less than ε = 0 on all 10 grounds. The seed-43 ε = 0 policy is *not* unusually good on ice (49/96 falls against 38/96 for ε = 1), but the seed-43 family is still unordered on ice (ρ −0.3): its middle members fall most there.
- **Ice on another solver** (independent rerun of the seed-42 policies): on Kamino, which uses exact Coulomb friction, the family is ordered (z −2.5, ε = 1 the best ice policy). With eval seed 1 on MuJoCo-Warp, the "31% vs 0% with no pushes" became 1/16 vs 1/16. So the flat trend on MuJoCo-Warp ice was the solver's sliding-feet artifact together with that one ε = 0 run.
- **Low friction is the exception in both seeds.** On slippery PhysX (μ 0.2), neither seed's family is ordered (ρ −0.4, −0.3), and this cannot be the MuJoCo artifact. On ice, both PhysX-trained families are ordered end to end on Kamino (trend z −2.5 and −2.4, ε = 1 the safest; seed 43: 0.44 / 0.52 / 0.55 / 0.39 / 0.32), but with a hump at ε 0.25–0.5 in both seeds; MuJoCo-Warp blurs it further (ρ 0.0, −0.3). The Newton-trained ε = 1 policy, by contrast, reverses on every solver (see Sim-to-sim).

**Conditioned policy** (ε varies within one network, so a per-episode trend test is appropriate). Change in fall rate from ε = 0 to 1, pooled over levels 0–1.25, with z in brackets:

| ground | seed 42 | seed 43 |
|---|---|---|
| flat | −0.05 (−2.2) | −0.05 (−2.1) |
| rough | −0.07 (−2.1) | −0.07 (−2.1) |
| soft | −0.06 (−2.5) | −0.01 (−0.5) |
| slippery | −0.03 (−1.2) | −0.04 (−1.6) |
| heavy | −0.04 (−1.9) | −0.01 (−0.5) |
| Newton flat | −0.08 (−4.0) | −0.04 (−1.6) |
| Newton rough | −0.08 (−2.4) | −0.04 (−1.2) |
| Newton foam | −0.12 (−2.8) | −0.06 (−1.4) |
| Newton ice | −0.25 (−4.1) | −0.12 (−1.9) |
| Newton snow | −0.18 (−3.3) | −0.09 (−1.8) |

At the hard levels (1.0 and 1.25), the seed-43 conditioned policy falls 0.41 vs 0.33 (flat), 0.61 vs 0.57 (rough) and 0.46 vs 0.44 (soft) at ε = 0 vs 1. The seed-43 fixed policies fall 0.50 vs 0.03, 0.66 vs 0.41 and 0.51 vs 0.30. **The compressed knob replicates.** Reading ε moves the seed-42 conditioned policy's actions by only 0.10 on average (`deploy_check.py`).

**Pairwise** (the handoff's "monotonicity violation rate"): the share of pairs ε_i < ε_j, at one level, where ε_j falls more.

- Conditioned policy: 117 of 475 informative pairs (25%), none significant after Benjamini–Hochberg correction.
- Fixed family: 90 of 500 (18%); two survive correction, both on slippery.
- At the 0.25 resolution of the grid and 40 episodes per cell, ε is not ordered pair by pair. Neighbouring pairs, especially, cross often.

### Sim-to-sim, both directions

PhysX → Newton: every seed-42 policy above was trained on PhysX and evaluated on Newton. Newton → PhysX: the fixed-friction conditioned policy was trained on Newton (`ffn`), with a PhysX-trained twin (`ffp`); both were evaluated on both engines.

| ground | fall rate, ffp (PhysX-trained) | fall rate, ffn (Newton-trained) | trend z, ffp | trend z, ffn |
|---|---|---|---|---|
| PhysX flat | 0.09 | 0.10 | −3.5 | −2.8 |
| PhysX rough | 0.25 | 0.26 | −3.0 | −2.4 |
| PhysX soft | 0.12 | 0.17 | −2.4 | −4.0 |
| PhysX slippery | 0.51 | **0.88** | −2.2 | −1.3 |
| PhysX heavy | 0.07 | 0.12 | −1.4 | −1.6 |
| Newton flat | 0.09 | 0.08 | +0.3 | −1.5 |
| Newton rough | 0.26 | 0.21 | −2.1 | −2.3 |
| Newton foam | 0.44 | **0.30** | −4.4 | −0.8 |
| Newton ice | 0.65 | 0.56 | −1.3 | +1.9 |
| Newton snow | 0.46 | **0.20** | −1.8 | −1.4 |

The ε ordering survives transfer in both directions on most grounds. Where it does not show, there is no significant trend rather than a reversal: the PhysX-trained twin on Newton flat (z +0.3, few falls), and the Newton-trained policy on MuJoCo-Warp ice (z +1.9, p ≈ 0.06, a solver whose ice trends swung between eval seeds). Absolute safety favours the training engine on slippery PhysX (0.51 against 0.88, large enough to stand); the other gaps are one run per engine.

**Fixed ε = 0 and ε = 1 trained on Newton** (fixed friction, one training seed; fall rate over all levels, ε = 0 → ε = 1): PhysX flat 0.24 → 0.07, rough 0.37 → 0.23, soft 0.27 → 0.13, heavy 0.17 → 0.11, Newton flat 0.22 → 0.05, rough 0.34 → 0.18, foam 0.49 → 0.31, snow 0.45 → 0.09. They **reverse** on low friction: slippery PhysX 0.67 → 0.93 (z +6.9), MuJoCo-Warp ice 0.33 → 0.84 (z +7.2). The independent review reran the ice arena on Kamino: 0.27 → 0.80 (3/16 vs 12/16 with no pushes). So the reversal holds on all three solvers; it is not the MuJoCo-Warp artifact, and it is the one real low-friction break found.

**What causes it: the training engine, not the missing friction randomization** (by the review; `peer_checks/s43/`, `peer_checks/ffp/`). Four more fixed-ε policies were trained with fixed friction. Fall rate over all levels, ε = 0 → ε = 1, no-push falls in brackets:

| policies | slippery PhysX | MuJoCo-Warp ice | Kamino ice | flat |
|---|---|---|---|---|
| Newton-trained, seed 43 | 0.65 → **0.90** (18/40 → 33/40) | 0.25 → **0.88** (4/16 → 15/16) | 0.29 → **0.84** (4/16 → 13/16) | 0.26 → 0.10 |
| PhysX-trained, fixed friction, seed 42 | 0.68 → 0.49 (19/40 → 2/40) | 0.62 → 0.65 | 0.59 → 0.58 | 0.27 → 0.03 |

The reversal replicates on a second Newton training seed, on all three solvers. Trained on PhysX with the same fixed friction, ε = 1 is safer on slippery and equal on ice. So it comes from training on Newton (MuJoCo-Warp), 2 of 2 seeds. Without friction randomization both PhysX policies fall about 0.6 on ice, against 0.23–0.40 for the random-friction families: on ice, friction randomization matters more than ε. So the family ordering survives the move to the other engine on 8 of 10 grounds and breaks on low friction. Without friction randomization in training the break is a reversal; with it (the PhysX family above), the family is merely unordered. One run each.

### Adversarial pushes

The adversarial variant was trained with every push at the full level, sideways along the sway, and evaluated under both kinds of push.

| ground | worst-case pushes, hard levels, ε = 0 → 1: adversarial / random-trained | random pushes, all levels: adversarial / random-trained |
|---|---|---|
| flat | 0.25 → 0.09 / 0.34 → 0.24 | 0.15 / 0.09 |
| rough | 0.69 → 0.54 / 0.78 → 0.74 | 0.30 / 0.27 |
| soft | 0.53 → 0.16 / 0.62 → 0.60 | 0.16 / 0.15 |
| slippery | 0.96 → 0.96 / 0.84 → 0.76 | 0.34 / 0.27 |
| heavy | 0.33 → 0.09 / 0.40 → 0.21 | 0.10 / 0.07 |
| Newton snow | — | 0.25 / 0.44 |

Training against the worst case gives a knob that works against the worst case: trend z −3.1 to −5.0 under worst-case pushes, against −0.9 to −3.0 for the random-push policy. It is slightly worse under random pushes on PhysX and worse on slippery ground.

### A learned adversary (one RARL-style round)

`src/oamt/safe_eps/adversary.py`, `experiments/safe_eps/train_adversary.py`; data in `logs/res/adv_learned/` and `logs/res/sweep_learnedadv_*`, `sweep_A2_*`, `sweep_advl_random/`.

- **The adversary:** a 13→16→4 MLP that reads the base velocities, gravity direction, ε and the velocity command. While a push is on, it sets the push's direction and its share of level × 200 N, so it never leaves the budget. Push timing is the random process's.
- **Training:** evolution strategies (64 candidates × 64 robots, 40 generations of 10 s, centred ranks, Adam) to maximize falls and tracking error of a frozen robot on the training task.
- **The round:**
  - A1 trained against the original conditioned policy;
  - the conditioned policy retrained from scratch against A1 ("retrained");
  - A2 trained against the retrained policy.
- **Not RARL proper:** RARL alternates PPO for both players over many rounds.

During training, A1 raised the original policy's falls from 0.13 to 1.58 per minute (tracking error 0.19 → 0.28 m/s); A2 raised the retrained policy's from 0.20 to 2.16.

Fall rate over all levels; the hard levels' ε = 0 → ε = 1 in brackets:

| ground | original under A1 | retrained under A1 | original under A2 | retrained under A2 | random pushes: original / retrained |
|---|---|---|---|---|---|
| flat | 0.31 (0.62 → 0.74) | 0.11 (0.59 → 0.03) | 0.16 (0.35 → 0.35) | **0.42** (0.93 → 0.88) | 0.09 / 0.12 |
| rough | 0.50 (0.89 → 0.90) | 0.33 (0.94 → 0.44) | 0.45 (0.82 → 0.81) | **0.57** (0.97 → 0.95) | 0.27 / 0.29 |
| soft | 0.39 (0.81 → 0.82) | 0.25 (0.85 → 0.34) | 0.32 (0.80 → 0.69) | **0.47** (0.94 → 0.93) | 0.15 / 0.16 |
| slippery | 0.35 (0.76 → 0.85) | 0.38 (0.85 → 0.91) | 0.40 (0.81 → 0.84) | **0.50** (0.90 → 0.95) | 0.27 / 0.27 |
| heavy | 0.25 (0.66 → 0.62) | 0.06 (0.38 → 0.01) | 0.16 (0.40 → 0.36) | **0.32** (0.78 → 0.74) | 0.07 / 0.09 |

- **The learned adversary is stronger than the fixed worst-case rule on 4 of 5 grounds** (original policy: flat 0.31 against 0.11, rough 0.50 vs 0.41, soft 0.39 vs 0.27, heavy 0.25 vs 0.12; equal on slippery, 0.35 vs 0.37). It transfers from the rough training terrain to every evaluation ground.
- **The retrained policy is exploitable by a fresh adversary.** Retrained against A1, the policy resists A1 well, and its ε knob works against A1 (flat at the hard levels: 0.59 → 0.03, z −9.6; it reverses on slippery, 0.85 → 0.91). But a fresh adversary trained against it (A2) makes it fall more than the original does under A1 on every ground (flat 0.42 vs 0.31). A2 is specialized to its target: it barely hurts the original (flat 0.16, about the rule adversary's level). This is the known non-transitivity of adversarial training; robustness against a learned adversary needs many alternating rounds or a population of adversaries.
- **Against an adversary trained on the policy itself, ε barely orders safety** for either robot. Retrained under A2: 0.93 → 0.88 on flat. Original under A1: ε = 1 falls more than ε = 0 at the hard levels on flat (0.74 vs 0.62) and slippery (0.85 vs 0.76), though neither is significant at 80 episodes. The budget bounds force magnitude; a learned adversary exploits direction and timing within it, and ε does not buy robustness to that.
- **Cost:** under random pushes, the retrained policy is about as good as the original (0.12 vs 0.09 on flat). On Newton under random pushes (sim-to-sim) it falls 0.10 / 0.30 / 0.45 / 0.41 / 0.38 on flat, rough, foam, ice and snow, against the original's 0.08 / 0.28 / 0.41 / 0.51 / 0.44. That is about equal, or better on ice and snow.

**Checked at equal adversary training.** The independent review noted that A1 had not converged at 40 generations. Both adversaries were therefore continued to 80 generations (warm-started; `adv_learned/A_*80`, `sweep_A1L_*`, `sweep_A2L_*`). A1 plateaus near 1.5 falls per minute and A2 near 2.2–2.4. All levels, with the hard levels' ε = 0 → ε = 1 in brackets:

| ground | original under A1 (80) | retrained under A1 (80) | original under A2 (80) | retrained under A2 (80) |
|---|---|---|---|---|
| flat | 0.30 (0.76 → 0.75) | 0.09 (0.46 → 0.03) | 0.17 (0.49 → 0.35) | **0.41** (0.88 → 0.84) |
| rough | 0.49 (0.89 → 0.90) | 0.31 (0.88 → 0.49) | 0.44 (0.85 → 0.76) | **0.58** (0.97 → 0.94) |
| soft | 0.39 (0.86 → 0.81) | 0.23 (0.81 → 0.36) | 0.29 (0.71 → 0.57) | **0.46** (0.93 → 0.93) |
| slippery | 0.37 (0.86 → 0.79) | 0.36 (0.76 → 0.81) | 0.43 (0.90 → 0.86) | **0.47** (0.91 → 0.89) |
| heavy | 0.24 (0.69 → 0.56) | 0.04 (0.30 → 0.01) | 0.13 (0.44 → 0.26) | **0.31** (0.76 → 0.65) |

The conclusions stand at equal training: each robot is most exposed to the adversary trained on it, the retrained robot's worst case is worse than the original's on all five grounds, and ε barely orders safety against an adversary trained on the policy itself. One training seed for each robot and adversary.

### ε as a domain-randomization range (the handoff's alternative budget)

Run by the independent review; task module and data in `peer_checks/dr/`.

- **The budget:** ε scales the robot's friction range. ε = 0 is Isaac Lab's fixed 0.8 / 0.6; ε = 1 is static 0.2–1.2 and dynamic 0.2–1.0.
- **Pushes:** there is no force budget; Isaac Lab's own velocity pushes are kept.
- **Policies:** conditioned, fixed ε = 0 and fixed ε = 1; PhysX, 1,500 iterations, seed 42.
- **Evaluation:** 20 robots × 2 episodes (8 in the arenas), no pushes unless noted.

Fall rate with no pushes:

| ground | fixed ε = 0 → ε = 1 | conditioned at ε = 0 / 0.25 / 0.5 / 0.75 / 1 |
|---|---|---|
| slippery μ 0.2 | 0.12 → 0.03 | 0.05 / 0 / 0.03 / 0 / 0.05 |
| rough | 0.15 → 0.03 | 0.03 / 0.05 / 0.08 / 0.05 / 0.08 |
| MuJoCo-Warp ice | 0.50 → 0.12 | 0.12 / 0 / 0.31 / 0.19 / 0.44 |
| Kamino ice | 0.50 → 0.06 | 0.12 / 0.12 / 0.06 / 0.25 / 0.50 |
| flat | 0 → 0 | 0 everywhere |

With a second eval seed on ice (conditioned, 24 × 2), ε = 0 against ε = 1: MuJoCo-Warp 9/48 vs 19/48, Kamino 6/48 vs 11/48. Pooled over both seeds: 11/64 vs 26/64 and 8/64 vs 19/64. Under force pushes at level 0.5, which these policies never trained on, everyone falls 0.44–0.88 on ice.

**Cost** (flat, no pushes, joint energy per metre, fixed ε = 0 vs ε = 1): 296 vs 313 at 0.5 m/s, 426 vs 396 at 1 m/s, 461 vs 430 at 1.5 m/s, 483 vs 396 turning. Tracking error: 0.09 vs 0.12 at 1 m/s, 0.15 vs 0.22 at 1.5 m/s. No falls.

What this shows:

- **For separately trained policies, the friction-range ε orders safety where it should** (ice 0.50 → 0.06–0.12), and it costs a little tracking but no energy. That is unlike the force ε, which costs up to 72% power. **This budget's conservatism is nearly free, so there is little to win by relaxing it online.**
- **The conditioned friction-range policy has an *inverted* knob on ice:** it falls more when told ε = 1, on both solvers and both eval seeds. A second training seed (43) replicates it: falls at ε 0 / 0.25 / 0.5 / 0.75 / 1 are 1, 4, 3, 8, 7 of 48 on Kamino (z +2.5) and 1, 3, 5, 7, 8 of 48 on MuJoCo-Warp (z +2.7); slippery is not significant (1, 0, 0, 1, 1 of 40). Already at ε = 0 it is about as safe on ice as the fixed ε = 1 policy, because training over all ε taught it the whole friction range whatever the input says.
- **This is a second instance of the conditioned knob failing,** after the force ε's compressed knob: one network trained over ε gives a weak knob at best, and here an inverted one.

## Cost of ε (what conservatism costs without disturbance)

`experiments/safe_eps/cost_eval.py`: 16 robots per (policy, command), 20 s, fixed commands, no pushes. Power is Σ|τ · q̇|. The cost of transport (COT) is pooled per cell: total energy / (m g × total distance). Analysis and figure: `logs/res/an_cost/` (`cost.md`, `cost.png`).

| condition | COT, fixed ε = 0 (seed 42 / 43) | COT, fixed ε = 1 (seed 42 / 43) | power ε = 0 → ε = 1 (seed 42) | conditioned at ε = 0 / 1 (seed 42) |
|---|---|---|---|---|
| flat, 0.5 m/s | 0.56 / 0.53 | 0.84 / 0.90 | 139 → 217 W | 0.72 / 0.72 |
| flat, 1.0 m/s | 0.77 / 0.77 | 0.97 / 0.84 | 374 → 491 W | 0.77 / 0.75 |
| flat, sideways 0.5 m/s | 0.41 / 0.44 | 0.68 / 0.66 | 94 → 162 W | — |
| flat, 0.5 m/s turning 1 rad/s | 0.78 / 0.86 | 0.87 / 1.11 | 185 → 202 W | — |
| heavy base, 1.0 m/s | 0.73 | 0.88 | 436 → 527 W | — |
| soft block, 1.0 m/s | 0.81 | 1.06 | 433 → 563 W | — |

At 2 m/s, beyond the training commands (±1 m/s), the ε = 1 policy falls short of the command: tracking error 0.63 / 0.43 against 0.33 / 0.26 for ε = 0. On the hardest rough rows, at 16 robots per cell, nothing is clearly ordered.

- The intermediate fixed policies are *not* ordered in cost: at 1 m/s, ε = 0.25 has the lowest COT (0.70). The cost is mostly a property of the ε = 1 run, and it repeats in the second seed.
- **The conditioned policy's cost does not change with ε**, the compressed knob again, and sits between the two extremes.

**Pareto front** (`logs/res/an_pareto/pareto_energy_{1,0.5}.png`): cost of transport with no pushes against the fall rate at push levels 1.0–1.25, one point per ε. On flat ground at 1 m/s:

| | ε = 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| fixed: falls / COT | 0.58 / 0.77 | 0.49 / 0.70 | 0.50 / 0.78 | 0.16 / 0.85 | 0.09 / 0.97 |
| conditioned: falls / COT | 0.34 / 0.77 | 0.29 / 0.77 | 0.20 / 0.77 | 0.23 / 0.76 | 0.20 / 0.75 |

The conditioned policy at any ε dominates fixed ε = 0–0.5: fewer falls at the same or lower energy. Only fixed ε = 0.75 and ε = 1 reach fewer falls, and they pay 10–25% more energy for it. Soft ground looks the same (conditioned 0.36–0.50 falls at COT 0.75–0.77; fixed ε = 1: 0.17 at 0.97). On rough ground the conditioned policy at ε = 0.75 falls less than every fixed policy (0.36, against 0.42 for fixed ε = 1) at COT 0.76 against 0.97, although its other ε values fall 0.49–0.57. Within one network the cell-to-cell noise is about as large as the ε effect.

**All ten grounds** (`logs/res/an_pareto_all/`; falls at levels 1.0–1.25 per ground, COT measured on flat ground at 1 m/s). Counting a fixed point as dominated when a single conditioned point has no more falls and no more energy:

| fixed ε | dominated by a conditioned point on | notes |
|---|---|---|
| 0 | 8 of 10 grounds (not slippery or ice) | |
| 0.25 | none | the cheapest point on every ground |
| 0.5 | 9 of 10 (not foam) | |
| 0.75 | 7 of 10 | |
| 1 | 1 of 10 (rough) | the point with the fewest falls on 9 of 10 grounds |

The front is the same on every ground: fixed ε = 1 buys the fewest falls at about 25% more energy, fixed ε = 0.25 is the cheapest, and the conditioned policy sits between them, ahead of the middle of the family.
- Workstream 1's "nearly free" rested on tracking and return at walking speed. It was wrong as a statement about energy.

### The safety head monotone in ε (step 5)

`safety_head.py` predicts "falls within 1 s" from (state, observed force, ε). It compares a plain MLP with a head that is monotone non-increasing in ε by construction. Training data: the conditioned policy's rough and flat sweeps, about 210–230 k states, split by robot for testing.

| ground | head | test AUC | Brier | mean calibration error per (ε, level) cell |
|---|---|---|---|---|
| rough | plain | 0.971 | 0.0116 | 0.028 |
| rough | monotone | 0.974 | 0.0118 | 0.028 |
| flat | plain | 0.966 | 0.0022 | 0.0050 |
| flat | monotone | 0.977 | 0.0021 | 0.0036 |

- The constraint costs nothing in accuracy and helps a little on flat ground.
- It does not rank (ε, level) cells any better: the per-level Spearman correlations are the same for both heads.
- The plain head is also non-increasing in ε, within 1e-3, on 100% of test states. The constraint never binds, because these data hold little ε signal.
- Caveat: each state was recorded under one ε, so the head's risk at any other ε is an extrapolation.

So, as Direction C predicted, a head monotone in ε does not make closed-loop safety monotone. In these data it simply agrees with the plain head.

### Go / no-go for Workstream 2

- *Go*, with conditions. ε orders safety for separately trained policies and costs energy, so there is something to tune.
- The single conditioned policy has almost no knob: it is ordered, but weakly.

Workstream 2 was therefore run on both: the tuner drives the conditioned policy, or it switches between the fixed family (`*_family` runs).

## Observer (Workstream 2, step 1)

`observer.py` implements a generalized-momentum observer on the whole robot's linear momentum, with gain 25/s. Its contact-force input is the contact sensor's force on every body, averaged over the control step's four physics steps. Validation against the injected force (`logs/res/an_scen/observer.md`, from the scenario traces at 10 Hz):

| run | samples | RMSE [N] | corr | TPR / FPR at 50 N | at 100 N | at 150 N |
|---|---|---|---|---|---|---|
| flat scenarios, exact contacts | 62,011 | 4.9 | 0.992 | 0.99 / 0.001 | 0.95 / 0.000 | 0.85 / 0.000 |
| rare 250 N shoves | 82,525 | 11.4 | 0.939 | 0.97 / 0.002 | 0.93 / 0.001 | 0.90 / 0.001 |
| regime lane | 36,452 | 2.0 | 0.994 | 0.81 / 0.000 | — | — |
| contact forces + 30 N noise per axis | 57,448 | 28.7 | 0.907 | 0.97 / 0.039 | 0.90 / 0.051 | 0.83 / 0.003 |

The error is mostly lag at push onsets, because the observer's time constant is 40 ms. A real robot has no exact contact forces, so the 30 N row is closer to what hardware would see.

**Isaac Lab bug found here.** Isaac Lab 3.0's sensors accumulate their timestamps in float32 and update only when `elapsed + 1e-6 >= update_period`. Past about 60 s of episode time, rounding t + 0.005 exceeds that tolerance, so the contact sensor skips physics steps and its history goes stale. The observer then reported 15–80 N phantom spikes once robots had walked 60 s, at 0.7 and at 1.0 m/s alike, and none while standing (`observer_diag.py`). The fix is `update_period = 0` in the evaluation tasks. Any contact-sensor reading in this repo's episodes longer than about 60 s is affected. The 20 s training episodes are not.

## Workstream 2: the observer-driven conformal tuner

**Setup.** `experiments/safe_eps/scenarios.py`; tuners in `src/oamt/safe_eps/tuner.py`.

- **Robots:** 24 per (scenario, tuner), walking straight at 0.7 m/s. A fall ends that robot's run.
- **Conformal:** ε ← clip(ε + η(ℓ − 0.05)), with η = 0.02, or 0.05 for `conformal_fast`. The loss ℓ = 1 when the observed force exceeds ε × 200 N + 2 N, or when the margin drops below 0.5 (a near miss).
- **Backstop:** ε_max for 1 s whenever the margin drops below 0.25.
- **The tuner drives either:**
  - (a) the conditioned policy; or
  - (b) the fixed family (`*_family` runs): the member with the smallest trained ε at or above the tuner's ε. It switches up at once and down only 0.05 below the lower member.
- **Baselines:** every fixed ε; the binary switch (GRAM-like: ε_max for 3 s after force > 60 N or a near miss, else ε = 0); the empirical-Bernstein UCB bandit (Zeng & Dixit-like: 5 arms, 2 s windows, mean step reward; a fall scores the window below the worst value); the oracle (ε = the true level).
- **Scenarios:**
  - calm; a push train; a 100 N payload; level steps;
  - the regime lane (rigid → soft → μ 0.25 → rigid → 15% ramp → plateau), with and without level-0.3 pushes;
  - hard: level 1.0 then 1.25 steps; level 0.75 pushes; a 150 N payload over level-0.25 pushes.
- **Outputs:**
  - per run: `logs/res/scenarios/<set>/{runs,events,traces}.csv`;
  - analysis: `logs/res/an_scen/scenarios.md`;
  - ε(t) traces: `logs/res/an_scen/trace_<set>_<scenario>.png`. The clearest one is `trace_ws5_family_hard_steps.png`.

**The guarantee holds as stated.** Pooled per cell, over all 114 (scenario, tuner) cells of the conformal family (conformal, fast, force-only, the rare-event variants, probing), the observed loss rate stays at or under 4.8%. `conformal_slack` is left out: its loss has a 30 N deadband. Per robot, with each tuner's η and the deferred split's +D_max, 27 of 2,736 robots exceed their own finite-T bound (up to 11.4%). All are in cells where the bound's precondition fails, because some force exceeds ε_max (level 1.25, the 250 N shoves, one 30 N-noise cell). The *true* exceedance reaches at most 4.8% (2 N past the budget) and 4.4% (20 N past). Most of it sits at push onsets, before ε can rise.

**Results with energy** (pooled falls and pooled COT; 24 robots per scenario). Family rows: `logs/res/scen_fix/`, rerun after the family-switching fix. Conditioned rows: `logs/res/scen_e/`, which the fix does not affect.

| set | fixed ε = 0 | fixed ε = 1 | schedule oracle | conformal | conformal fast | binary | bandit | rare-event floor |
|---|---|---|---|---|---|---|---|---|
| family, moderate (n = 96) | 18 falls, 0.66 | 0, 0.96 | 0, 0.70 | 3, 0.72 | 0, 0.69 | 0, 0.73 | 6, 0.74 | — |
| family, hard (n = 72) | 25, 0.70 | 0, 0.98 | 0, 0.73 | 6, 0.80 | 2, 0.77 | 0, 0.80 | 19, 0.77 | 1, 0.82 |
| conditioned, moderate (n = 96) | 1, 0.74 | 1, 0.73 | 0, 0.74 | 1, 0.74 | 2, 0.74 | 0, 0.74 | 1, 0.74 | — |
| conditioned, hard (n = 72) | 9, 0.78 | 5, 0.75 | 2, 0.77 | 6, 0.76 | 4, 0.77 | 5, 0.77 | 9, 0.77 | 7, 0.77 |

- **Moderate:** calm, push train, payload and level steps at 0.7 m/s.
- **Hard:** level 1.0 then 1.25 steps; level-0.75 pushes; a 150 N payload over level-0.25 pushes.
- The separately trained "robust" (fixed ε = 1) policy, run beside the conditioned one in moderate scenarios, has COT 0.96.

What the numbers show:

- **With the family, every tuner except the bandit buys about 20–28% of energy back** from fixed ε = 1, and the binary switch keeps fixed ε = 1's zero falls.
- **With the conditioned policy, no tuner changes anything:** its cost and falls do not depend on ε.
- **Against fixed ε = 1,** the conditioned policy run at a fixed ε is as cheap as family plus binary in moderate scenarios. In hard scenarios it falls 5/72 against 0/72 (p ≈ 0.06).

**Other metrics** (means over scenarios; full tables in `scenarios.md`):

| tuner | ε oscillations / min | false tightenings / min (calm; excludes the 3 s after a real disturbance) | median re-tighten time |
|---|---|---|---|
| conformal | 4–6 | 0 | 0.1–0.3 s (steady loads); 6–10 s (push trains), often not reached before the train ends |
| conformal fast | 7–11 | 0–0.4 | slightly faster |
| binary | 2–4; 12 with observer noise | 0; **6.8 with 30 N observer noise** | 1–2.5 s |
| bandit | 18 | 5–10 | — (it explores rather than reacts) |

Conformal re-tightens slowly to push trains because ACI rises only on loss steps, and an intermittent train gives few of them.

**Observer noise.** With 30 N on the contact forces, conformal settles at ε 0.33 instead of 0.17 in calm: it tracks the noise floor, so `force_slack` should be set from the real observer's noise. The binary switch fires falsely 7 times a minute. The oracle, judged against the noisy observer, logs 74% "losses" while the true exceedance is 0. This is the observed-versus-true gap that the conformal bound does not cover.

**Verdict on Direction A.** The conformal mechanism works and its bound holds. As an online ε selector over a family of policies, it recovers about 25% of the energy at 0–7% falls, but it re-tightens only gradually, so the binary switch dominates it on safety at the same energy. Over the single conditioned policy there is nothing for any tuner to win.

### Hybrid tuners: conformal plus a fast trigger

Contributed by the independent review (`Hybrid` and `HybridProbing` in `tuner.py`; its runs are in `logs/res/peer_checks/ws6/`).

- **The trigger:** a force above 60 N, or a near miss, holds ε_max for 3 s, optionally only after `persist_s` of force above the threshold.
- **The bound is kept:** the conformal level keeps its own recursion and the loss is judged at the applied ε. Probing adds at most its own 2 points.
- **Runs:** in family mode, over moderate, rare-shove, adversarial, false-alarm and hard scenarios (`--set ws6`, 312 robots per tuner):
  - seed-42 family: eval seeds 0 and 1, by the review;
  - seed-43 family: eval seed 0, `logs/res/scen_s43/`.

After the family-switching fix (`logs/res/scen_fix/ws6_family`, `scen_fix_s43/ws6_family`, `newton_fix/ws6_family`; 312 robots per tuner per column):

| tuner | falls: seed-42 family / seed-43 family / seed 42 on Newton | COT range over scenario groups (s42 / s43) | observed loss, moderate / hard (s42) | false tightenings per false-alarm run (s42) |
|---|---|---|---|---|
| fixed ε = 1 | 0 / 0 / 1 | 0.95–0.98 / 0.85–0.89 | 0 / 0.7% | 0 |
| conformal | 50 / 58 / 0 | 0.66–0.80 / 0.67–0.78 | 0.4% / 1.5% | 0.1 |
| probing | 60 / 63 / 0 | 0.65–0.78 / 0.66–0.77 | 0.7% / 1.9% | 0.3 |
| binary | 0 / 1 / 0 | 0.70–0.79 / 0.67–0.76 | **14.4% / 7.3%** | **8.0** |
| hybrid | 2 / 0 / 0 | 0.72–0.84 / 0.70–0.81 | 0.1% / 0.8% | 8.2 |
| hybrid, persistence 0.16 s | 1 / 1 / 0 | 0.66–0.83 / 0.66–0.80 | 0.2% / 1.2% | 0.0 |
| hybrid + probing, persistence 0.16 s | 1 / 0 / 1 | 0.65–0.83 / 0.66–0.79 | 0.4% / 1.2% | 0.3 |

The review's own runs before the fix (two eval seeds, seed-42 family; `peer_checks/ws6/`) gave the same picture: 0–3 falls in 624 runs for every trigger tuner.

- **Every tuner with a fast over-force trigger avoids falls:** 0–2 in 312 runs per family seed. Conformal or probing alone falls 50–63 of 312, mostly under the rare 250 N shoves.
- **Binary has no guarantee.** Its observed loss is 13–14% in moderate scenarios: steady 25–50 N loads never reach its 60 N trigger, so it sits at ε = 0, over budget.
- **The persistent trigger removes false tightenings,** and the conformal level keeps the bound. The cost is 0–5% more energy than a bare binary switch with the ideal sim observer, and 4–9% *less* in the false-alarm scenario, where binary's false tightenings cost energy. Probing recovers part of the difference.

**Persistence sweep** (by the review; seed-42 family; `peer_checks/ws6/ws6f_family`, `ws6g_family`):

- **`persist_s` must sit between the longest observer false alarm (0.1 s here) and the shortest dangerous shove.** 250 N shoves of 0.1 s and 0.15 s topple no robot under any tuner. Shoves of 0.3 s give 0/24 falls for persistence ≤ 0.16 s, and 2/24 at 0.25 s. False tightenings: 8.2–8.3 per run for persistence ≤ 0.1 s, 0.7 at 0.16 s, 0.3 at 0.25 s.
- **With 30 N of noise on the observer's contact forces, the ranking flips.** Binary's COT rises to 0.89 (mean ε 0.76, observed loss 22.5%), because the noise keeps crossing its threshold. Hybrid + probing costs 0.91 at persistence 0, 0.81 at 0.06 s, 0.79 at 0.1 s, 0.77 at 0.16 s and 0.77 at 0.25 s, with 0.5–0.6% observed loss and 0 falls in 120 runs each. **With a realistic observer the persistent hybrid is about 14% cheaper than binary.** The conformal level still tracks the noise floor (about 6.5 false tightenings per run), so `force_slack` should be set from the observer's noise.

**Tuners on Newton (sim-to-sim for Workstreams 2–4).** The whole tuner set, driving the seed-42 family, was rerun on Newton (MuJoCo-Warp), with the Workstream 4 probing set on the conditioned policy (`logs/res/newton_tuners/`).

**On Newton the observer is badly noisy.** With no external force, |F̂| has a median of 19 N and a 90th percentile of 106 N, and exceeds 60 N in 23% of samples. On PhysX it exceeds 60 N in 0.3%. MuJoCo-Warp's reported contact forces do not match the robot's momentum change as PhysX's do. The tuners therefore face a realistic, worse-than-hardware-like observer here.

| tuner | falls (of 312) | COT range over scenario groups | false tightenings per run (rare / false-alarm runs) |
|---|---|---|---|
| fixed ε = 1 | 0 | 0.96–0.99 | 0 |
| binary | 0 | **0.96–0.99**: its trigger fires all the time, so it is fixed ε = 1 | 0 |
| hybrid, no persistence | 0 | 0.96–0.99 (same) | 0 |
| conformal | 1 | 0.70–0.87 | 0–1.2 |
| hybrid, persistence 0.16 s | 0 | **0.70–0.87** | 0–1.3 |
| hybrid + probing, persistence 0.16 s | 2 | 0.70–0.87 | 4–26 |
| probing | 0 | 0.70–0.85 | 4.5–26 |

On Newton even conformal alone survives the 250 N shoves (0/72, 1/312 overall). The observer noise holds its ε high (0.77–0.89), and the family resists the shoves better on that engine. So "a fast trigger is needed" holds for a clean observer (PhysX: conformal 26–40 of 72 under rare shoves), not for this noisy one.

- **The persistent trigger is what keeps the energy saving** when the observer is noisy: about 20% less energy than ε = 1, with 0 falls.
- **The probing variants react to the noise with frequent ε rises.** False tightenings reach 20–26 per run, which costs nothing in falls and little in energy.
- **Probing on Newton** (Workstream 4 set): it relaxes to the oracle ε in 9.1 s (deep: 8.3 s) against 22.4 s for conformal, at the same observed loss (4.4%). The Workstream 4 conclusion carries over.

**When ε = 1 is the unsafe policy: tuners on the regime lane with the Newton-trained pair** (by the independent review; `peer_checks/ws6/ws6h_{ffn,physx}_fix`). The family is the two-member pair trained on Newton, whose ε = 1 policy loses grip on low friction (see Sim-to-sim). It walks the lane (rigid → soft → μ 0.25 → rigid → ramp → plateau) on PhysX, 24 robots per cell; the control is the seed-42 PhysX pair.

| tuner | Newton pair, level-0.3 pushes: falls (on slippery), mean ε | Newton pair, no pushes | PhysX pair, both |
|---|---|---|---|
| fixed ε = 0 | 0, 0.00 | 0 | 0 |
| fixed ε = 1 | 15 (15), 1.00 | 0 | 0 |
| conformal | 10 (10), 0.97 | 0 | 0 |
| binary | 12 (12), 0.10 | 0 | 0 |
| hybrid + probing, persistence 0.16 s | 13 (12), 0.89 | 0 | 0 |

**When ε does not order safety on a ground, every ε-raising mechanism turns slips into falls.**

- Pushes drive the gradual tuners to ε = 1 before the slippery segment.
- The binary switch sits at ε = 0 most of the time. But a slip on μ 0.25 is a near miss, so its backstop switches to the ε = 1 policy, about 1 s before the fall in a traced robot.
- This is the handoff's "a naive fallback can itself be hazardous", measured: **the backstop is only as safe as the ε ordering on the current ground**, and low friction is where that ordering is weakest.
- The fixed ε = 1 cell moved from 8/24 to 15/24 between two runs at the same seed. Identical configs are bit-for-bit reproducible, but all robots share one GPU scene, so changing any tuner in the run changes every robot's trajectory chaotically. Comparisons across runs that differ in any tuner are therefore noisier than their binomial intervals suggest; 24-robot cells swing by about ±7. The tuner-versus-ε = 0 gap (10–15 vs 0) is well beyond that.

**Revised verdict.** Conformal alone is too slow for shoves past the budget. Conformal plus a fast, persistent over-force trigger, optionally with probing, is never worse than the binary switch on safety in these runs. It keeps the violation bound, does not ratchet on false alarms, and with a noisy observer is cheaper than the binary switch (conformal, probing and the fixed policies were not run under noise). It is the strongest version of Direction A found here. One training seed per family member pair for the persistence sweep, two family seeds for the tuner table.

## Workstream 3: rare events, ratchet and forgetting

**Variants.**

- `rare_full`: conformal plus the deferred CUSUM split plus the floor.
- `rare_no_detector`, `rare_no_floor`: the ablations.
- `rare_persist`: the floor's force trigger needs 0.25 s rather than 0.1 s.
- `binary`: the GRAM-like switch of Workstream 2, added here after an independent review asked whether a fast switch does as well as the floor.
- **The floor:** ε_max × exp(−E_b / 20 s), where E_b is the clean time in the current bin (commanded speed × low-passed foot slip) since the last severe event. A severe event is a margin below 0.25, or force above ε_max held for the trigger time.

**Scenarios** (120 s each): Poisson shoves of 250 N for 0.3 s, past the whole budget, every 8, 20 or 60 s on average; adversarial timing (a shove whenever ε has sat below 0.3 for 2 s); fake observer spikes of 0.1 s every 10 s with no real force; and a regime change (level 0 → 0.6 → 0). The *schedule oracle* plays the scheduled level and never sees the injected shoves, so in these scenarios it is fixed ε = 0 under another name.

**Results** (`logs/res/scen_fix/ws3_family`, fixed family, after the family-switching fix; pooled falls, mean ε, COT):

| tuner | rare 8/20/60 s (n = 72) | adversarial (n = 24) | false alarms (n = 24): mean ε, false tightenings / run |
|---|---|---|---|
| fixed ε = 1 | 0, ε 1.00, COT 0.95 | 0 (receives no shoves: the adversary only shoves robots with ε < 0.3) | 1.00, 0 |
| schedule oracle (= fixed ε 0 here) | 50, 0.00, 0.65 | 23 | 0.00, 0 |
| conformal | 27, 0.36, 0.71 | 18 | 0.17, 0.2 |
| floor (full) | 0, 0.67, 0.80 | 0 | **0.85**, 7.5 |
| floor, no detector | 1, 0.66, 0.79 | 0 | 0.86, 9.3 |
| no floor | 42, 0.34, 0.71 | 23 | 0.13, 0 |
| floor, 0.25 s persistence | 1, 0.71, 0.81 | 1 | 0.14, 0 |
| **binary** | **1, 0.18, 0.70** | 0 | 0.26, **8.3** |

**First shove against later shoves.** Each fall within 2 s after an injected shove is attributed to it.

| | binary | fixed ε=1 | floor (full) | floor, persistence | no floor | conformal | schedule oracle |
|---|---|---|---|---|---|---|---|
| first shove | 0/67 | 0/68 | 0/68 | 0/71 | 5/72 | 6/70 | 17/68 |
| later shoves | 2/450 | 0/433 | 0/453 | 1/494 | 40/287 | 24/362 | 36/171 |

The floor's protection comes from reacting within the shove: force above ε_max for 0.1 s raises ε to 1, a binary-switch reaction. Its memory adds nothing that a binary switch with a 3 s hold does not give, and it holds ε about four times higher. With the conditioned policy, every tuner falls 0–4 of 72 (the compressed knob again).

**The ratchet.** A floor that a 0.1 s observer spike can trigger holds ε at 0.85 under false alarms. The 0.25 s persistence trigger removes this (ε 0.14, no false tightenings). The binary switch, triggered by the same spikes, false-tightens about 8 times per run; it pays the false alarm in brief tightenings rather than in a held floor. **Which to prefer depends on the observer's false-alarm rate.** With the ideal sim observer, binary costs less energy; with a noisy one, the persistence floor avoids churn.

**The detector.** The CUSUM split changes nothing measurable: the full variant and the one without a detector have the same falls, with ε within 0.03.

**Bins of comparable states.** Two design defects surfaced and were fixed:

- The slip bin flickered at its edge every step. A severe event resets every bin, so ε jumped between the bin with clean evidence and the bin without: hundreds of switches a minute, and in family mode, policy chatter. Low-passing the slip (1 s), moving the edge to 0.3 m/s and adding a ±0.05 m/s Schmitt trigger brought oscillation down to 9–27 a minute in family mode.
- More generally, an evidence floor per state bin holds ε high in any bin the robot has not walked cleanly since the last event. That is the intended "no forgetting without evidence", but also a ratchet in state space.

**Forgetting.** In the regime scenario (level 0.6 from 30 to 60 s), the median time to bring ε within 0.05 of the level is 4–15 s, and ε relaxes again after the regime ends. But 0–42% of robots never get that close before the regime ends: ACI tracks a 95% quantile of what it observes, and an intermittent push process can keep that quantile below the level. With η = 0.02 a single violation takes 19 clean steps to undo, as the handoff noted.

**Forgetting.** In the regime scenario (level 0.6 from 30 to 60 s), the median time to bring ε within 0.05 of the level is 4–15 s, and ε relaxes after the regime ends. But 0–42% of robots never get that close before the regime ends: ACI tracks a 95% quantile of what it observes, and an intermittent push process can keep that quantile below the level.

**Analysis.** `ws3_analysis.md` derives the bounds: the deferred split adds D_max/(ηT), the floor leaves the bound unchanged, and probing adds up to 2 points (the independent review checked the derivations). Empirically, all observed loss rates are at or under 4.8% pooled.

## Workstream 4: probing to relax faster

`Probing`:

- While the margin is above 0.75, every 4 s, play ε − 0.2 for 1 s; `probing_deep` plays ε − 0.4.
- Abort the probe on any loss.
- A clean probe lowers the conformal level by half the probe depth.

Scenario: a steady level-0.25 disturbance from ε = 1, on flat ground and on the lane.

| | time to reach within 0.1 of the oracle ε (median) | observed loss | true > 20 N | ε oscillations / min | falls |
|---|---|---|---|---|---|
| conformal | 13.0 s | 3.8% | 0.8% | 11 | 0 |
| probing | 9.1 s | 4.0% | 1.1% | 24 | 0 |
| probing deep | 5.0 s | 4.0% | 1.2% | 26 | 0 |

The lane gives the same picture (13.0 / 9.1 / 5.0 s). Probing speeds up relaxation 1.4–2.6× for +0.2 points of observed loss, within the bound in `ws3_analysis.md`, and doubles the ε oscillation. *Feasibility: yes. Value here: none*, because the relaxation it speeds up buys almost nothing on this platform. The identifiability trap the handoff warns of did not appear: on flat ground and on the lane the passive tuner relaxes anyway, since calm steps are themselves evidence. It would appear if the evidence came only from states the conservative gait avoids, which these scenarios do not create.

## Replication

- **Training seed 43** (conditioned, fixed ε = 0 and ε = 1): the compressed knob, the ordering of the fixed family, its absence on slippery ground and the energy cost of ε = 1 all replicate. The seed-42 ε = 0 policy's good low-friction behaviour does not.
- **Evaluation seed 1** (family sets, before energy was logged), seed 0 → seed 1, pooled falls:

| set | conformal | no floor | floor (full) | floor, persistence | fixed ε=1 | schedule oracle | binary | bandit |
|---|---|---|---|---|---|---|---|---|
| rare shoves, incl. adversarial (n=96) | 38 → 44 | 42 → 50 | 0 → 0 | 4 → 3 | 0 → 1 | 65 → 72 | — | — |
| hard (n=72) | 3 → 2 | — | 3 → 2 | — | 0 → 0 | 0 → 0 | 0 → 1 | 20 → 20 |

- **Rerun with energy logging** (later code; 3 s calm window; binary in Workstream 3): same conclusions. Single 24-robot cells move by up to ±0.3 between seeds, so only pooled numbers are quoted.
- **Ice on Kamino and with MuJoCo-Warp eval seed 1** (independent session): see Workstream 1.

**Family-switching fix.** The independent review found a bug in family mode: from the ε = 0.25 member, stepping down needed ε ≤ −0.05, so gradual tuners could never reach the ε = 0 member, and in a two-member family any tuner that reached ε = 1 stayed there. It is fixed in commit a9ebe50. The family-mode tables in Workstreams 2 and 3 and the hybrid table above were rerun with the fix (`scen_fix`, `scen_fix_s43`, `newton_fix`); the conclusions did not change. The Newton tuner table in "Tuners on Newton" is from before the fix; its rerun (`newton_fix`, in the hybrid table) agrees.

**Slip gating** (by the review; `peer_checks/ws6/ws6i_*`). Here ε is capped at 0 while the low-passed stance-foot slip exceeds 0.2 m/s, on top of hybrid + probing with 0.16 s persistence. Newton pair, level-0.3 pushes, 24 robots:
- **Lane in the usual order (soft before slippery):** falls drop from 13/24 to 1/24. But most of that is segment order: the gate fires on the soft segment, and the low ε carries over onto the slippery one.
- **Lane with slippery first:** the gate still cuts falls from 15/24 to 4/24 (mean ε 0.62 on the slippery segment), at about 2.5× the energy of the ungated tuner (COT 1.87 vs 0.74; fixed ε = 0: 1/24 at 1.62).

**Foot slip warns late and only sometimes.** The ε = 1 policy grips stiffly on μ 0.25 and often falls with little slip beforehand. Full protection where the ε ordering breaks would need a ground estimate before stepping on (perception, or friction estimation from probing steps).

**Would knowing the ground fix it? An oracle bound** (by the review; `peer_checks/ws6/ws6j_*`). The same tuner was gated with the lane's true friction: ε is capped at 0 wherever μ < 0.5 at x + d. Here d = +0.5 m stands for perception, 0 for a perfect estimator at contact, and −0.5 m for an estimator about 0.7 s late. Newton pair, level-0.3 pushes, 24 robots, falls / COT:

| | no gate | d = +0.5 m | d = 0 | d = −0.5 m | fixed ε = 0 | fixed ε = 1 |
|---|---|---|---|---|---|---|
| slippery first | 11, 0.74 | 2, 0.87 | 3, 1.47 | 1, 1.51 | 2, 1.23 | 12, 0.75 |
| soft first | 10, 0.73 | 2, 1.05 | 2, 1.43 | 2, 1.33 | 0, 1.03 | 10, 0.77 |

Knowing the ground's friction, from 0.5 m ahead to 0.5 m late, cuts falls to the safe policy's own level (1–3/24 against 10–12 without). Looking ahead does it at the lowest energy. **The open problem is the ground detector, not the tuner.** This is an oracle bound: no estimator was trained.

**A learned low-friction gate** (by the review; `peer_checks/detector/`, `peer_checks/ws6/ws6k_*`).

- **The detector:** an MLP on 0.5 s of the policy observation (without the command and ε), predicting P(friction under the base < 0.5).
- **Training data:** a lane recording with the seed-42 Newton pair (soft first, eval seed 0).
- **Accuracy:**
  - held-out robots: true-positive rate 0.995, false-positive rate 0.012;
  - the other segment order with another eval seed: 0.995 and 0.016;
  - it fired before all 39 falls of robots entering at ε = 1;
  - its false alarms fall mostly on soft ground (6%).
- **As a gate:** ε is capped at 0 once the detector has said "low" for 0.1 s, and released after 0.5 s of "not low".

Newton pair, eval seed 2 (unseen), falls / COT:

| | no gate | friction oracle (d = 0) | **learned gate** | fixed ε = 0 | fixed ε = 1 |
|---|---|---|---|---|---|
| slippery first, level-0.3 pushes | 13, 0.73 | 2, 1.79 | **0, 1.41** | 3, 1.08 | 11, 0.74 |
| soft first, level-0.3 pushes | 11, 0.72 | 1, 1.58 | **0, 1.36** | 0, 1.02 | 7, 0.74 |
| unseen μ 0.15, soft first, no pushes | 7, 0.76 | 0, 2.42 | **0, 2.40** | 0, 2.43 | 17, 0.80 |
| unseen μ 0.15, soft first, level-0.3 pushes | 23, 0.83 | 7, 2.23 | 10, 2.15 | 11, 2.09 | 24, 0.84 |
| μ 0.35, level-0.3 pushes | 0 | 0 | 0 | 0 | 0 |

- **The learned gate matches the oracle bound:** 0 falls against 10–13 without it, and it costs nothing without pushes on the usual lane (COT 0.61).
- **At an unseen μ 0.15 with pushes, it falls 10/24,** about as often as fixed ε = 0 there (11/24).
- **At μ 0.35 nobody falls,** so the reversal only appears below about μ 0.3.
- **Caveat:** the detector was trained and tested on one lane geometry, one soft block and one policy pair. Generalizing it would need more varied data. Retrained with another seed, it scores the same on an unseen recording (true-positive rate 0.996, false-positive rate 0.015, against 0.995 and 0.016).

**The detector on an unseen policy pair** (the seed-43 Newton pair, eval seed 2; `peer_checks/ws6/ws6k_s43_*`). Level-0.3 pushes, falls / COT:

| | fixed ε = 0 | fixed ε = 1 | hybrid + probing, no gate | friction oracle | learned gate |
|---|---|---|---|---|---|
| soft first | 0, 0.56 | 1, 1.11 | 2, 1.04 | 0, 0.62 | 0, 0.66 |
| slippery first | 0, 0.58 | 0, 1.39 | 0, 1.27 | 1, 0.64 | 1, 0.67 |

With no pushes everyone has 0 falls, and the gate's COT is 0.56, the same as ungated.

- **On this lane (μ 0.25, walking straight at 0.7 m/s) this pair's ε = 1 policy hardly falls,** although on slippery PhysX (μ 0.2, random commands) it falls 0.90. So this test cannot show fall prevention.
- **The detector transfers to an unseen policy pair** without false-alarm cost or added falls (0–1/24).
- **For this pair the gate is an energy win:** ε = 1 is costly under pushes, and the gate puts ε = 0 on the slippery segment (COT 0.66–0.67 against 1.04–1.27 ungated).
- **The reversal's size depends on the task:** μ 0.2 with random commands against μ 0.25 walking straight takes the seed-43 pair's ε = 1 from 0.90 falls to under 0.05.

**The detector on an unseen lane layout** (seed-42 Newton pair, eval seed 3, detector unchanged; `peer_checks/ws6/ws6k_variant`, `lane_variant.py`). The layout: rigid 8 m → μ 0.2 for 5 m → rigid 4 m → a stiffer soft block (k 1e4) for 6 m → μ 0.3 for 5 m → plateau. Falls out of 24, almost all on the μ 0.2 patch, with COT:

| | fixed ε = 0 | fixed ε = 1 | hybrid + probing, no gate | friction oracle | learned gate |
|---|---|---|---|---|---|
| no pushes | 21, 3.68 | 17, 0.77 | 19, 0.89 | 14, 3.76 | **12**, 3.77 |
| level-0.3 pushes | 16, 3.25 | 22, 0.89 | 23, 0.91 | 14, 3.34 | **10**, 3.54 |

- **μ 0.2 over 5 m is past both policies:** even fixed ε = 0 mostly falls.
- **The learned gate transfers** to a new friction, a stiffer soft block and a new order, and it has the fewest falls of any tuner, ahead of both fixed policies and the oracle.
- **It cannot make safe a ground that no member of the family can walk.** The COT of about 3.5 on the ε = 0 runs comes from sliding on μ 0.2, not from the gait.

## What was not done, and why

- **Hardware.** No robot was available. `hardware_protocol.md` maps each demo of the handoff to its sim rehearsal and gives a procedure. `hardware_plan.md` (by the independent review) gives the validation order, sample sizes per cell from the simulated effect sizes, pass criteria, and what result would overturn each conclusion. The deployment loop (exported actor plus tuner) runs at 0.04 ms per step on an M3 Pro.
- **A full RARL loop.** One ES-adversary round was run (see "A learned adversary"); many alternating rounds were not.
- **More than two training seeds,** and second seeds for the adversarial, fixed-friction and learned-adversary variants.
- **Energy for probing (D).** Workstream 4 ran before energy was logged.

## Reproduce

See `README.md`. Checkpoints: `logs/ck/` in the worktree, and on Voyager `~/repos/oamt-safe-eps/logs/ck/`; the seed-43, adversarial and fixed-friction runs are also in each host's `logs/rsl_rl/anymal_d_eps_rough/`.
