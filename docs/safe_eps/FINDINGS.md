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
2. **Does ε order safety? (Workstream 1)** On average yes, with two caveats. *Fixed-ε policies* order falls strongly: from ε = 0 to 1 the fall rate drops 18–35 points on 8 of 10 grounds (all significant), including Newton and grounds never seen in training. **The ordering breaks on low friction.** On Newton ice there is no trend (z = +0.6): the ε = 1 policy falls 31% with no pushes at all, while the ε = 0 policy falls 0%. On slippery ground the trend is weak and not significant. *The single ε-conditioned policy* orders falls in the right direction on all 10 grounds, but **its knob is compressed**: only 3–8 points on the training-like grounds. It is much safer than the ε = 0 policy at ε = 0, and less safe than the ε = 1 policy at ε = 1. One network trained over ε gives a much weaker knob than separately trained policies.
3. **Conservatism is nearly free here.** With no pushes, the ε = 1 policy tracks as well as the ε = 0 policy and loses about 5% of return; the conditioned policy loses 0–2%. So relaxing ε has little to win on this platform.
4. **Observer.** The momentum observer recovers the injected force with correlation 0.99 and 5 N RMSE (the error is lag at push onsets). With 30 N of noise on the contact forces it has 29 N RMSE and 4–5% false alarms at a 50 N threshold. Finding a bug along the way: Isaac Lab's float32 sensor timestamps skip contact-sensor updates after about 60 s of episode time, which made the observer report 15–80 N of phantom force. The fix is `update_period = 0` (see the Observer section).
5. **Tuners (Workstream 2).** The conformal tuner does what its guarantee says: its observed loss rate stays at or under the 5% target in every scenario (at most 4.8%). But it never beats "always ε = 1". With the conditioned policy, no tuner differs from fixed ε at these sample sizes (falls 3–12%, overlapping intervals). Driving the fixed family, conformal falls 4% in the hard scenarios and 40% under rare 250 N shoves, where fixed ε = 1 falls 0%. A GRAM-like binary switch matches fixed ε = 1 and the oracle in the hard scenarios (0 of 72), but it triggers falsely 7 times a minute once the observer is noisy. The Zeng & Dixit-like bandit is the worst tuner (28% falls in the hard family scenarios, 18 ε switches a minute).
6. **Rare-event floor (Workstream 3).** The floor is what makes relaxation safe under rare shoves past the budget: 0 of 96 falls against 38 to 42 of 96 without it, at mean ε 0.71. The CUSUM split adds nothing measurable. A floor triggered by a 0.1 s force spike ratchets on false alarms (mean ε 0.85 against 0.34 without a floor); requiring 0.25 s of persistence removes that at a cost of 4 of 96 falls. A floor kept per bin of "comparable states" chatters between bins unless bin membership is sticky.
7. **Probing (Workstream 4).** Probes reach the oracle ε in 5–9 s against 13 s for passive conformal, at 0.2 percentage points more observed loss and 0.3 more of >20 N exceedance, with twice the ε oscillation. That is within the 2-point bound of `ws3_analysis.md`. It is feasible, but worth little here, since a high ε costs almost nothing.
8. **Bottom line.** On this platform the premise that conservatism is costly and worth relaxing online does not hold: robustness to pushes up to 200 N is nearly free in tracking and return. The defensible contributions are the negative or nuanced Direction C findings, the floor result (Direction B), and the evaluation protocol. A setting where a high ε really costs something is the prerequisite for Directions A and D to matter.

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
- The raw p < 0.05 counts stay near what chance gives. The largest excesses are 6 against 3.0 expected on ice and 5 against 3.0 on slippery (both fixed family); only the two slippery pairs survive correction.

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
- Return drops about 5% for the fixed ε = 1 policy (24.2 vs 25.5 on flat; 24.0 vs 25.5 on soft) and 0–2% for the conditioned policy. The return terms were not broken down; the torque and smoothness penalties are the likely source.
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

**The guarantee holds as stated.** Across all 114 (scenario, tuner) cells of the conformal family (conformal, fast, force-only, the rare-event variants, probing), the observed loss rate stays at or under 4.8%. `conformal_slack` is left out: its own loss has a 30 N deadband, so this metric does not apply to it. The bound allows up to 5% + (1 + η)/(ηT), which is 6.7% for 60 s runs. The *true* exceedance (force above the budget by more than 2 N) reaches at most 4.8%, and at most 4.4% by more than 20 N. Most of it sits at push onsets, before ε can rise. A shove shorter than the observer lag plus a few control steps is always outside the budget, unless ε was already high.

**Pooled falls** (Wilson 95% intervals):

| set | fixed ε=0 | fixed ε=1 | oracle | conformal | conformal fast | binary | bandit |
|---|---|---|---|---|---|---|---|
| hard, conditioned policy (n=72) | 0.12 [0.07, 0.22] | 0.07 [0.03, 0.15] | 0.03 [0.01, 0.10] | 0.08 [0.04, 0.17] | 0.06 [0.02, 0.13] | 0.07 [0.03, 0.15] | 0.12 [0.07, 0.22] |
| hard, fixed family (n=72) | 0.40 [0.30, 0.52] | 0.00 [0, 0.05] | 0.00 [0, 0.05] | 0.04 [0.01, 0.12] | 0.03 [0.01, 0.10] | 0.00 [0, 0.05] | 0.28 [0.19, 0.39] |

Moderate scenarios (calm, push train, payload, steps and the lane, conditioned policy): no falls worth counting anywhere. Every tuner is within 0.012 m/s of the best fixed ε in hindsight on tracking.

**Other metrics** (means over scenarios; full tables in `scenarios.md`):

| tuner | ε oscillations / min | false tightenings / min (calm) | median re-tighten time |
|---|---|---|---|
| conformal | 4–6 | 0 | 0.1–0.3 s (steady loads); 6–10 s (push trains), often not reached before the train ends |
| conformal fast | 7–11 | 0–0.4 | slightly faster |
| binary | 2–4; 12 with observer noise | 0; **6.8 with 30 N observer noise** | 1–2.5 s |
| bandit | 18 | 5–10 | — (it explores rather than reacts) |

Conformal re-tightens slowly to push trains because ACI rises only on loss steps, and an intermittent train gives few of them.

**Observer noise.** With 30 N on the contact forces, conformal settles at ε 0.33 instead of 0.17 in calm: it tracks the noise floor, so `force_slack` should be set from the real observer's noise. The binary switch fires falsely 7 times a minute. The oracle, judged against the noisy observer, logs 74% "losses" while the true exceedance is 0. This is the observed-versus-true gap that the conformal bound does not cover.

**Verdict on Direction A.** The mechanism works and its bound holds. But here it brings no measurable gain over the trivial policy "always ε = 1": falls are equal or worse, tracking within 0.01 m/s, return within 5%. Driving the conditioned policy, it cannot gain, because the policy barely responds to ε. Driving the fixed family, it is slower than a binary switch to protect, because it re-tightens gradually on loss steps.

## Workstream 3: rare events, ratchet and forgetting

**Variants.**

- `rare_full`: conformal plus the deferred CUSUM split plus the floor.
- `rare_no_detector`, `rare_no_floor`: the ablations.
- `rare_persist`: the floor's force trigger needs 0.25 s rather than 0.1 s.
- **The floor:** ε_max × exp(−E_b / 20 s), where E_b is the clean time in the current bin (commanded speed × low-passed foot slip) since the last severe event. A severe event is a margin below 0.25, or force above ε_max held for the trigger time.

**Scenarios** (120 s each): Poisson shoves of 250 N for 0.3 s, past the whole budget, every 8, 20 or 60 s on average; adversarial timing (a shove whenever ε has sat below 0.3 for 2 s); fake observer spikes of 0.1 s every 10 s with no real force; and a regime change (level 0 → 0.6 → 0).

**Pooled falls under the rare shoves** (rare 8/20/60 s plus adversarial, n = 96 each):

| driving | conformal | no floor | full | no detector | persist 0.25 s | fixed ε=1 | oracle |
|---|---|---|---|---|---|---|---|
| fixed family | 38 (40%) | 42 (44%) | **0** | 0 | 4 | 0 | 65 (68%) |
| conditioned policy | 1 | 2 | 0 | 0 | 1 | 0 | 2 |

Mean ε with the floor is 0.71 against 1.0 for fixed. The oracle falls most, since it cannot anticipate a shove; this is the case for holding a margin rather than tracking the level. The conditioned policy survives these shoves at any ε, the compressed-knob finding again.

**The ratchet.** With the 0.1 s trigger, a 0.1 s fake spike counts as a severe event: in the false-alarm scenario `rare_full` holds ε at 0.85 (family) or 0.67 (conditioned), against 0.34 or 0.11 without a floor, with 1.6–4 false tightenings a minute. `rare_persist` removes this (ε 0.33 or 0.10, no false tightenings) and keeps most of the protection (4 of 96 falls). **The persistence threshold has to sit above the longest false alarm the observer produces. That is a tunable trade-off, not a free fix.**

**The detector.** The CUSUM split changes nothing measurable (`rare_full` vs `rare_no_detector`: the same falls, ε within 0.03). Under these scenarios the floor does all the work. The split's only visible effect is lower peak ε right after a lone transient, which is its design.

**Bins of comparable states.** Two design defects surfaced and were fixed:

- The slip bin flickered at its edge every step. A severe event resets every bin, so ε jumped between the bin with clean evidence and the bin without: hundreds of switches a minute, and in family mode, policy chatter. Low-passing the slip (1 s), moving the edge to 0.3 m/s and adding a ±0.05 m/s Schmitt trigger brought oscillation down to 9–27 a minute in family mode.
- More generally, an evidence floor per state bin holds ε high in any bin the robot has not walked cleanly since the last event. That is the intended "no forgetting without evidence", but also a ratchet in state space.

**Forgetting.** In the regime scenario (level 0.6 from 30 to 60 s), the median time to bring ε within 0.05 of the level is 4–15 s, and ε relaxes again after the regime ends. But 0–42% of robots never get that close before the regime ends: ACI tracks a 95% quantile of what it observes, and an intermittent push process can keep that quantile below the level. With η = 0.02 a single violation takes 19 clean steps to undo, as the handoff noted.

**Analysis.** `ws3_analysis.md` gives the bounds:

- The deferred split adds D_max/(ηT) to the conformal bound.
- The floor leaves the bound unchanged, since losses are judged at the applied ε.
- Probing adds up to 2 points.

Empirically, every variant's observed loss rate stayed at or under 4.8%.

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

## Replication with another evaluation seed

The family-mode sets were rerun with eval seed 1 (same policies; `logs/res/seed1/`). Pooled falls, seed 0 → seed 1:

| set | conformal | no floor | floor (full) | floor, persistence 0.25 s | fixed ε=1 | oracle | binary | bandit |
|---|---|---|---|---|---|---|---|---|
| rare 250 N shoves (n=96) | 38 → 44 | 42 → 50 | 0 → 0 | 4 → 3 | 0 → 1 | 65 → 72 | — | — |
| hard scenarios (n=72) | 3 → 2 | — | 3 → 2 | — | 0 → 0 | 0 → 0 | 0 → 1 | 20 → 20 |

False-alarm mean ε: full floor 0.85 → 0.85, persistence 0.33 → 0.33. Every conclusion above holds. Single 24-robot cells move by up to ±0.3 between seeds (for example oracle rare_60), so only pooled numbers are quoted.

## What was not done

- An RARL-style ε-bounded adversary (optional in Workstream 1). The random push process stands in for it.
- A second training seed. Each policy has one seed, so the conditioned-versus-fixed contrast rests on one run of each. Only the evaluation seed was varied (above).
- Hardware. The deployment path does run on macOS: `deploy_check.py` runs the exported actor plus the tuner at 0.04 ms per control step on an M3 Pro CPU (0.29 ms on MPS).
- A setting where a high ε costs something: a payload-heavy or speed-critical task, or a gait-quality cost. That is where Directions A and D could pay off, and it is the next experiment to run.

## Reproduce

See `README.md`. Checkpoints: Voyager `~/repos/oamt-safe-eps/logs/ck/` and the Mac worktree `logs/ck/`. Every CSV records its commit in the header.
