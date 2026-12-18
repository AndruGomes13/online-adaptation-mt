# Safe online adaptation of a robustness budget ε: findings

ANYmal-D, Isaac Lab 3 on PhysX, with Newton for the shifted evaluations. One training seed per policy, 1,500 iterations, 4,096 robots, seed 42. Branch `safe-eps`, code at the commit in each CSV's header line. Results are in `logs/res/` of the worktree; the figures named below are in `logs/res/an_sweep/` and `logs/res/an_scen/`.

**ε** is a physical budget: the largest external force on the base is ε × 200 N, about 0.4 of the robot's weight. During training, pushes run within the budget: shoves (0.1–0.3 s), gusts (1–3 s) and straight-down loads (2–6 s), one at a time, each of magnitude U(0.5, 1) × ε × 200 N. In evaluation the push **level** is set separately from the ε the policy reads. Level 1.25 is beyond every budget.

**Policies.**

- **Conditioned:** one policy with ε ~ U(0, 1), redrawn every 4–12 s. The actor reads ε; the critic also reads the push force.
- **Fixed family:** five policies trained at ε = 0, 0.25, 0.5, 0.75 and 1.
- All six use the same base task: the benchmark's random-friction rough task with a privileged critic, with Isaac Lab's own velocity pushes removed.

## Summary

1. **Novelty (Workstream 0).** No direction is taken outright.
   - B (rare-event-aware ε dynamics) is open.
   - A (a conformal tuner on a physical budget, driven by an observer) and C (whether ε orders safety) are partially done.
   - D (probing) is established in control, though not for this setting.
2. **Does ε order safety? (Workstream 1)** On average yes, with two caveats. *Fixed-ε policies* order falls strongly: from ε = 0 to 1 the fall rate drops 18–35 points, significant on 8 of 10 grounds, including Newton and grounds never seen in training. **The ordering breaks on low friction.** On Newton ice there is no trend (z = +0.6): the ε = 1 policy falls 31% with no pushes at all, while the ε = 0 policy falls 0%. On slippery ground the trend is weak and not significant. *The single ε-conditioned policy* orders falls in the right direction on all 10 grounds, but **its knob is compressed**: only 3–8 points on the training-like grounds. It is much safer than the ε = 0 policy at ε = 0, and less safe than the ε = 1 policy at ε = 1. One network trained over ε gives a much weaker knob than separately trained policies.
3. **Conservatism is nearly free here.** With no pushes, the ε = 1 policy tracks as well as the ε = 0 policy and loses about 5% of return; the conditioned policy loses 0–2%. So relaxing ε has little to win on this platform.
4. **Observer.** The momentum observer recovers the injected force with correlation 0.99 and 5 N RMSE (the error is lag at push onsets). With 30 N of noise on the contact forces it has 29 N RMSE and 4–5% false alarms at a 50 N threshold. Finding a bug along the way: Isaac Lab's float32 sensor timestamps skip contact-sensor updates after about 60 s of episode time, which made the observer report 15–80 N of phantom force. The fix is `update_period = 0` (see the Observer section).
5. **Tuners (Workstreams 2–4).** See below.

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

Change in fall rate from ε = 0 to 1, pooled over levels 0 to 1.25 (z < 0 means fewer falls at larger ε):

| ground | conditioned: slope (z) | fixed family: slope (z) |
|---|---|---|
| flat | −0.05 (−2.2) | −0.23 (−9.3) |
| rough | −0.07 (−2.1) | −0.24 (−7.7) |
| soft | −0.06 (−2.5) | −0.24 (−9.1) |
| slippery (μ 0.2) | −0.03 (−1.2, n.s.) | −0.05 (−1.6, n.s.) |
| heavy (× 1.5 mass) | −0.04 (−1.9, p 0.06) | −0.18 (−8.1) |
| Newton flat | −0.08 (−4.0) | −0.26 (−10.2) |
| Newton rough | −0.08 (−2.4) | −0.27 (−8.0) |
| Newton foam arena | −0.12 (−2.8) | −0.24 (−4.9) |
| **Newton ice arena** | −0.25 (−4.1) | **+0.03 (+0.6, n.s.)** |
| Newton snow arena | −0.18 (−3.3) | −0.35 (−6.8) |

**Monotonicity violation rate** (the handoff's metric): the share of pairs ε_i < ε_j, at one level, where ε_j falls more often. Pairs with both rates at 0% or both at 100% are left out.

- Conditioned policy: 117 of 475 pairs (25%), none significant after correction.
- Fixed family: 90 of 500 pairs (18%). Two are significant after correction, both on slippery ground.
- The raw p < 0.05 counts stay at or below what chance gives (for example 6 against 3.0 expected on ice for the fixed family), except on slippery.

So at the 0.25 resolution of the ε grid, with 40 episodes per cell, ε is *not* reliably ordered pair by pair, but the trend is real.

**Fall rate at the hardest levels** (mean of levels 1.0 and 1.25), and with no pushes:

| ground | cond ε=0 | cond ε=1 | fixed ε=0 | fixed ε=1 | no pushes: cond ε=0 / cond ε=1 / fixed ε=0 / fixed ε=1 |
|---|---|---|---|---|---|
| flat | 0.34 | 0.20 | 0.57 | 0.09 | 0 / 0 / 0 / 0 |
| rough | 0.49 | 0.54 | 0.85 | 0.42 | 0.12 / 0.07 / 0.05 / 0.03 |
| soft | 0.50 | 0.36 | 0.65 | 0.18 | 0 / 0 / 0 / 0 |
| slippery | 0.65 | 0.59 | 0.57 | 0.50 | 0.05 / 0.03 / 0 / 0.05 |
| heavy | 0.21 | 0.12 | 0.45 | 0.06 | 0 / 0 / 0 / 0 |
| Newton flat | 0.36 | 0.14 | 0.64 | 0.03 | 0 / 0 / 0 / 0 |
| Newton rough | 0.54 | 0.46 | 0.78 | 0.34 | 0.10 / 0.07 / 0.10 / 0.07 |
| Newton foam | 0.94 | 0.84 | 0.78 | 0.72 | 0 / 0 / 0 / 0 |
| Newton ice | 0.75 | 0.44 | 0.28 | 0.38 | **0.56 / 0.19 / 0.00 / 0.31** |
| Newton snow | 0.72 | 0.78 | 0.91 | 0.50 | 0.12 / 0 / 0.06 / 0 |

What this shows:

- **The conditioned network compresses the knob.** Its ε = 0 behaviour is far more robust than a policy that never saw pushes (flat: 0.34 vs 0.57 falls). Its ε = 1 behaviour is far less robust than a policy that always saw them (Newton flat: 0.14 vs 0.03). Reading ε moves its actions by only 0.10 on average (about 0.05 rad of joint target; `deploy_check.py`). A tuner that drives this policy therefore has a narrow range to work with.
- **The ordering does not survive the shift to ice.** The policy trained at ε = 1 falls 31% on Newton ice with no pushes; the one trained at ε = 0 falls none. Whatever the robust gait does differently (not measured here), it costs grip on ice. On the slippery PhysX block the fixed family is also nearly flat in ε. The conditioned policy happens to order ice the other way (0.56 falls at ε = 0, 0.19 at ε = 1), so "which ε is safer on ice" depends on how ε was trained, not on ε.

**The cost side** (`tracking_by_level.png`, `pareto.png`):

- With no pushes, tracking error does not grow with ε in either family (flat: 0.11 m/s at ε = 0 and at ε = 1).
- Return drops about 5% for the fixed ε = 1 policy (24.2 vs 25.5 on flat; 24.0 vs 25.5 on soft) and 0–2% for the conditioned policy. That is the torque and smoothness penalties.
- Under pushes, larger ε tracks *better*, since fewer falls count as full error.

**There is no performance–safety trade-off to optimise on these grounds: ε = 1 is about as good everywhere except ice.**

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

The handoff asks for a go/no-go on monotonicity before building a tuner.

- *Go*, with conditions: ε orders safety on average, so a tuner can be built.
- But the knob is weak for the conditioned policy, the ordering breaks on low friction, and conservatism is nearly free.

So Workstream 2 was run on both the conditioned policy and the fixed family (the tuner then switches between the trained policies), and the write-up judges the tuners against "always ε = 1" as well as against the oracle.
