# Novelty check: online relaxation of a physical robustness budget

Date: 2026-12-18. Reading only; no code was run.

Scope: work from 2024 to 2026, plus older work that a reviewer would cite. It covers:

- policies conditioned on a disturbance, adversary, H-infinity or attack budget, or on a domain-randomization scale;
- choosing that budget online at deployment;
- conformal or ACI control of an RL policy's risk or robustness parameter;
- adaptation driven by a disturbance observer;
- CUSUM and rare-event control of conservatism;
- whether safety is monotone in a risk parameter;
- exploration under a safety filter (dual control).

About 45 web searches were run, in standard mode and in extended mode for niche phrasings. Arxiv abstract pages were fetched for every paper not marked "(snippet only)". The search terms covered:

- budget-, robustness- and epsilon-conditioned policies;
- uncertainty-set-conditioned and DR-range-conditioned policies;
- H-infinity locomotion;
- conformal or ACI combined with quadruped, Go2, safety filter, backup policy, runtime assurance or disturbance-bound MPC;
- momentum and disturbance observers combined with an RL policy;
- CUSUM, Page-Hinkley and changepoint methods for adapting conservatism;
- asymmetric and localized online conformal methods;
- monotone and risk-conditioned critics;
- non-monotone robustness under DR or adversarial strength;
- safe dual control and active exploration;
- the citations of Conformal Decision Theory, from a Semantic Scholar listing.

Limits:

- The Semantic Scholar citation list for Zeng & Dixit 2025 could not be retrieved (HTTP 429, three tries). Its follow-ups were searched by keyword only.
- Search coverage of November and December 2026 arXiv is thin.

## Hits

"Snippet only" means the paper was seen only in search-engine snippets, not on its abstract page.

| Work | Adapts | Signal | Guarantee | Hardware | Difference from the idea |
|---|---|---|---|---|---|
| Zeng, Dixit. Risk-Aware RL with Bandit-Based Adaptation for Quadrupedal Locomotion. arXiv 2510.14338, 2025 (project page lists ICRA 2026, snippet only). https://arxiv.org/abs/2510.14338 | Which of K separately trained CVaR-α policies runs: 5 in simulation (α 0.05 to 0.75), 3 arms on hardware | Episodic return; Empirical-Bernstein UCB with T=10 episodes | None for the selector. The paper notes that the bandit "overlooks execution risk" and assumes stationary returns | Go2: flat, ramp, grass with hidden cones | Discrete arms, return-based, episode granularity, no fallback. Risk is a CVaR level, not a physical budget. It already reports a non-monotone ordering in α (see C) |
| Lekeufack, Angelopoulos, Bajcsy, Jordan, Malik. Conformal Decision Theory. arXiv 2310.05921, 2023 (v3 2024; the arXiv page lists no venue). https://arxiv.org/abs/2310.05921 | A scalar decision parameter λ, through an ACI-style update. Applications include switching between a nominal and a backup policy | Realized loss | Long-run average loss ≤ target with no distributional assumptions, holding even against adversarial sequences | Robot planning around humans (sim and real-data replays) | Supplies the exact update rule in A. Not applied to an RL policy's physical budget or a locomotion robot |
| Huang, Sharma, Loquercio, Angelopoulos, Goldberg, Malik. Conformal Policy Learning for Sensorimotor Control Under Distribution Shifts. arXiv 2311.01457, 2023 (ICRA per Semantic Scholar). https://arxiv.org/abs/2311.01457 | Switches between base policies (safe vs fast), or feeds a conformal quantile into the policy | Conformal quantiles of controller observables | Finite-time detection and convergence guarantees | A physical quadruped (active perception); simulated driving | The closest "conformal drives the conservatism of a learned policy" result on a quadruped. Uses a quantile of an observable rather than a physical budget, and switching rather than a continuous budget. Its quantile-as-input variant did worse out of distribution than switching |
| Overman, Bayati. Calibrating Conservatism for Scalable Oversight. arXiv 2605.28807, 2026. https://arxiv.org/abs/2605.28807 | A conservatism level, raised after losses and relaxed after safe actions | Realized undesirable outcomes | CDT finite-time bound on average loss | None (SWE-bench, MACHIAVELLI) | The same "start conservative, relax with CDT" loop, for LLM agents. Shows that the generic mechanism is published |
| Wu, Pan, Ong, Xue. Cost-Aware Adaptive Conformal Inference for Runtime Assurance in Dynamic Environments. arXiv 2605.24463, 2026. https://arxiv.org/abs/2605.24463 | Uncertainty margins in a robust controller | Miscoverage weighted by violation cost | Bounds on long-run violation frequency and cumulative cost | Not stated | ACI on a margin for runtime assurance, with severity weighting. Not RL, not a locomotion budget |
| Shi, Jones. Disturbance-adaptive MPC for Bounded Average Constraint Violations. arXiv 2503.24169, 2025 (IFAC WC 2026). https://arxiv.org/abs/2503.24169 | The disturbance model or bound used by a robust MPC | Measured constraint violations | Recursive feasibility; bounds on average violations even with a wrong disturbance model | No (sim) | Structurally the closest to A: an online disturbance budget driven by violations, with an average-violation guarantee. MPC rather than an RL policy, and the loss is violations rather than an observer residual |
| Sinha, Schmerling, Pavone. Closing the Loop on Runtime Monitors with Fallback-Safe MPC. CDC 2023, arXiv 2309.08603. https://arxiv.org/abs/2309.08603 | Switch to a fallback | Calibrated OOD detector | Persistent feasibility of the fallback; calibrated detection | No (aircraft sim) | The fallback backstop in A. Binary switch, no relaxed budget |
| He, Zhang, Xiao, He, Liu, Shi. Agile But Safe (ABS). RSS 2024, arXiv 2401.17583. https://arxiv.org/abs/2401.17583 | Switch between an agile and a recovery policy | Learned reach-avoid value | Empirical (learned RA value) | Go1 | The reach-avoid backstop in A. No budget relaxation |
| Lin, Peng, Bansal. One Filter to Deploy Them All. arXiv 2412.09989, 2024. https://arxiv.org/abs/2412.09989 | A reachability safety filter (OCR-VN) conditioned on new obstacles and on estimated disturbance | LiDAR plus a disturbance-estimation module | Reachability-based, learned | Go1 | A disturbance estimate feeds the safety filter, not the policy's robustness budget. No conformal calibration |
| Guo, Ni, Liang, Ling, Hu, Caprio, Pucci, Pan. CoCoNav: Conformal Control for Safe Robot Navigation in Crowds. arXiv 2608.07751, 2026. https://arxiv.org/abs/2608.07751 | Horizon-wise trajectory-error bounds, through a conformal PI controller | Empirical coverage of prediction errors | Long-run coverage; a relax-then-verify planner | Quadruped | Online conformal control on legged hardware, but at the navigation and prediction level, not a locomotion policy's disturbance budget |
| Choi, Jung, Lee, Park. Online Conformal Shielding. arXiv 2612.10763, 2026. https://arxiv.org/abs/2612.10763 | Shield threshold deciding when an RL action is replaced | Partial safety feedback | High-probability bound on average safety cost of executed actions | No (ManiSkill, Safety-Gymnasium) | Online conformal threshold on an RL shield. Not a budget-conditioned policy |
| Kwon, Ingebrand, Topcu, Feng. Adaptive Shielding for Safe RL under Hidden-Parameter Dynamics Shifts. arXiv 2506.11033, 2025. https://arxiv.org/abs/2506.11033 | The shield's dynamics representation; conformal bounds | Transition data | Bounds on average cost rate | No (Safe-Gym) | Adapts the shield, not the policy's robustness level |
| Prinster et al. Conformal Policy Control. ICML 2026, arXiv 2603.02196. https://arxiv.org/abs/2603.02196 | β interpolating between a safe and an optimized policy | Calibration data from the safe policy | Finite-sample risk control, including non-monotone losses (under smoothness in β) | No (QA, biomolecular design) | "Loosen toward the aggressive policy only as far as calibration allows." Offline-calibrated, not robotics. Relevant to C and D |
| Guo, Prinster, Saria, Liu. High Probability Risk Control for Online Policy Learning. NeurIPS 2026, arXiv 2611.13163. https://arxiv.org/abs/2611.13163 | Policy selection during online learning | Weighted risk evaluator | Asymptotic high-probability risk control per round | No | Per-round high-probability control, stronger than ACI's long-run average. A reviewer may ask why A settles for the long-run version |
| Long, Yu, Li, Wang, Lin, Pang. Learning H-Infinity Locomotion Control. CoRL 2024 (PMLR 270), arXiv 2404.14405 (snippet only) | Training-time adversary strength under an H-infinity ratio constraint | n/a | Training constraint | Quadruped | Bounded adversary at training. The policy is not conditioned on the budget, and nothing is chosen at deployment |
| Zhang et al. SA2RT. AAAI 2026, arXiv 2507.08303. https://arxiv.org/abs/2507.08303 | Training-time sparse adversary under an attack budget | n/a | None | G1 | Budget used only in training |
| Schott, Gherbi, Hajri, Lamprier. Reward-Preserving Attacks for Robust RL. arXiv 2601.07118, 2026. https://arxiv.org/abs/2601.07118 | Per-state attack magnitude η during training, from a critic Q((s,a),η) | n/a | None stated | Not stated | A critic conditioned on the budget η exists here. The page does not show a policy conditioned on η or a deployment-time choice |
| Xie, Sodhani, Finn, Pineau, Zhang. Robust Policy Learning over Multiple Uncertainty Sets (SIRSA). ICML 2022, arXiv 2202.07013. https://arxiv.org/abs/2202.07013 | A policy π(a\|s,Ξ) conditioned on an uncertainty set; at test time the set is inferred by probabilistic sysID | Partial trajectory | Worst-case objective over the set | No | Closest "policy conditioned on the uncertainty set, chosen at test time". Picks the set by identification, not by risk calibration. Simulation only |
| Satheesh, Powell, Aggarwal. Distributionally Robust Self-Paced Curriculum RL. arXiv 2511.05694, 2025 (an RLJ 2026 version seen as snippet only). https://arxiv.org/abs/2511.05694 | Robustness budget ε as a context or curriculum during training | Learning progress | n/a | Not stated | ε is a training-time context. No deployment-time selection found |
| Yao, Liu, Cen, Zhu, Yu, Zhang, Zhao. CCPO. NeurIPS 2023, arXiv 2310.03718. https://arxiv.org/abs/2310.03718 | Policy and value conditioned on a cost threshold | Operator-set threshold | None | No | Conditioning on a safety level. Threshold set by hand, not adapted online. Follow-ups CCAC (ICLR 2025) and CAPS (AAAI 2025) are offline (snippet only) |
| Schneider, Frey, Miki, Hutter. Learning Risk-Aware Quadrupedal Locomotion using Distributional RL (DPPO). ICRA 2024, arXiv 2309.14246. https://arxiv.org/abs/2309.14246 | A single policy conditioned on a risk parameter | Operator command | None | ANYmal | Risk-conditioned locomotion. Risk is set by hand |
| Shi et al. Robust Quadrupedal Locomotion via Risk-Averse Policy Learning. ICRA 2024, arXiv 2308.09405 (snippet only) | Switch between a risk-neutral and a CVaR-0.5 policy | IQR of the return distribution | None | Quadruped | Two-level switching from a distributional signal |
| Han et al. PACE. arXiv 2611.27061, 2026. https://arxiv.org/abs/2611.27061 | Observer estimate of a lumped joint disturbance: feedforward compensation plus a policy input | Nonlinear disturbance observer | None | A real quadruped (11.5 kg payload) | Observer used as an input and for compensation, not to set a robustness budget |
| Lyu et al. ADAPT. arXiv 2606.16542, 2026. https://arxiv.org/abs/2606.16542 | Analytical whole-body disturbance observer estimate fed to the policy | Model-based residual wrench | None | G1 | Same as PACE: observer as observation, no budget |
| CARO, arXiv 2608.24217, 2026 (snippet only) | Joint-level residual as an adaptation input | Momentum-style residual | n/a | Unclear | Same as PACE |
| SAC-Loco, arXiv 2509.23223, 2025 (snippet only) | Switch between a compliant and a recovery policy; tunable compliance command | Learned safety critic | None | Quadruped | Conditioned on a compliance level, switched by a critic; no calibration |
| HWC-Loco, arXiv 2503.00923, 2025 (snippet only) | High-level choice between tracking and recovery controllers with a tunable weight α | Learned | None | Humanoid | Hand-tuned safety–task knob |
| Queeney et al. GRAM. RA-L, arXiv 2412.04323. https://arxiv.org/abs/2412.04323 | A robust adaptation module covering in-distribution and out-of-distribution dynamics | History or latent estimate | None stated | Quadruped | Shifts between adaptive and robust behaviour implicitly. No explicit budget or calibration |
| Yadav, Das, Song, Kaski, Pan. ARCADE. arXiv 2512.14331, 2025. https://arxiv.org/abs/2512.14331 | How much past data the dynamics model trusts; tempers memory on a detected changepoint | Changepoint posterior from likelihoods | Calibrated uncertainty (empirical) | Quadrotor (payload swing and drop) | Changepoint-gated forgetting, as in B, but for a model rather than a conservatism budget. No floor for rare events |
| Holzapfel, Brunzema, Trimpe. Event-Triggered Safe BO on Quadcopters (ETSO). L4DC 2024 (PMLR 242), arXiv 2312.08058. https://arxiv.org/abs/2312.08058 | Controller parameters through SafeOpt, reset on an event trigger | Mismatch between observed cost and the GP | Safety recovered across changes (empirical; SafeOpt-style) | Quadcopter | Event-triggered reset when the regime changes, relevant to B. Tunes gains, not a budget |
| Zecchin, Simeone. Localized Adaptive Risk Control (L-ARC). NeurIPS 2024, arXiv 2405.07976 (snippet only) | A threshold function g(x) in an RKHS | Loss feedback | Localized long-run risk; trade-off between localization and convergence speed | No | The statistical tool for "evidence per comparable state" in B. Not applied to control |
| Hu. Exposure-Window Online Occupancy Calibration and Learned Backups. arXiv 2611.37657, 2026. https://arxiv.org/abs/2611.37657 | Obstacle acceleration bounds, calibrated online | A tracker over the "exposure window" (time to reach the terminal set) | Empirical (zero collisions) | No | Same word "exposure", different meaning: time to the terminal set, not clean exposure in comparable states |
| Bai et al. HORIZON. arXiv 2606.05143, 2026. https://arxiv.org/abs/2606.05143 | Training curriculum over physical domains | Recoverability | n/a | Not stated | Reports that robustness is not monotone in domain count (C) |
| Dynamics Randomization Revisited, arXiv 2011.02404 (snippet only) | Which parameters to randomize | n/a | n/a | Laikago | Too much randomization gives conservatism without robustness (C) |
| Ben Naveed, Agrawal, Panagou. A Formal gatekeeper Framework for Safe Dual Control with Active Exploration. arXiv 2510.06351 (ACC 2026). Follow-up "Dual-gatekeeper" arXiv 2604.15507 (snippet only) | Explores to shrink parameter uncertainty only when it is provably safe, beneficial and within budget | Parameter bounds | Safety verified by the gatekeeper | No (quadrotor sim) | Dual control with a safety backstop (D). Parametric model, not an RL budget |
| Srinivasan, Panse, Chou. Planning to Learn (A-SLS). arXiv 2610.20925, 2026. https://arxiv.org/abs/2610.20925 | Robust adaptive MPC whose reachable sets account for future shrinking of uncertainty | Parameter estimates | Robust SLS with guaranteed future learning | Crazyflie; quadruped whole-body control example | Guarantees that conservatism will fall as learning proceeds (D). Not RL, no conformal |
| Capone, Cosner, Ames, Hirche. Learning Safe Control via On-the-Fly Bandit Exploration. ICML 2025, arXiv 2506.10279 (snippet only) | Explores when the CBF filter is infeasible | GP | Provable safety under an RKHS assumption | No (cruise control, quadcopter sim) | Exploration to restore filter feasibility (D) |
| Widmer, Kang, Sukhija, Hübotter, Krause, Coros. Tuning Legged Locomotion Controllers via Safe BO. CoRL 2023, arXiv 2306.07092. https://arxiv.org/abs/2306.07092 | Controller gains inside a probably-safe set | Cost and safety observations | SafeOpt-style high probability | Legged hardware | Safe exploration of parameters on legged hardware (D). Episodic, offline-ish |
| Margolis, Agrawal. Walk These Ways. CoRL 2022, arXiv 2212.03238. https://arxiv.org/abs/2212.03238 | Behaviour parameters as policy inputs, tuned by an operator | Human | None | Go1 | Precedent for a conditioned "knob" that is tuned at deployment |

## Verdicts

### A: conformal controller on a physical budget ε driven by a disturbance-observer residual, with a reach-avoid backstop

Partially done; the specific combination is open.

Every ingredient is published:

- The update rule is Conformal Decision Theory's (Lekeufack et al.).
- "Start conservative and relax with CDT" was just published for LLM agents (Overman & Bayati 2026).
- Online ACI on a safety margin for runtime assurance exists (Wu et al. 2026).
- Adapting a robust controller's disturbance bound from observed violations, with a guarantee on average violations, exists for MPC (Shi & Jones 2025/2026). This is the closest structural match.
- Conformal switching of a learned policy's conservatism on a physical quadruped exists (Huang et al. 2023).
- Online conformal control of bounds on legged hardware exists at the navigation level (CoCoNav 2026).
- Online selection of a locomotion robustness level exists, with a bandit over returns (Zeng & Dixit 2025).
- Feeding disturbance-observer estimates to an RL locomotion policy exists (PACE, ADAPT, CARO), and so does feeding them to a quadruped safety filter (Lin et al. 2024).
- Reach-avoid and fallback backstops exist (ABS; Sinha et al.).

I found no paper that does all of the following together:

1. conditions an RL locomotion policy on a continuous physical budget (push magnitude or DR scale);
2. drives that budget online with an ACI/CDT update whose loss comes from an observer's estimated wrench;
3. keeps an ε_max or reach-avoid fallback.

A reviewer will cite Zeng & Dixit, CDT, Huang et al., Shi & Jones, and Overman & Bayati, and may say "this is ACI with a new score." The defensible novelty is:

- the closed loop: ε changes the gait, which changes the residual the observer sees. The CDT/ACI long-run bound still holds, since it allows adversarial sequences, but what it bounds becomes endogenous to ε. That needs to be analysed;
- the physical, interpretable budget;
- legged hardware.

Be explicit that the ACI guarantee bounds the long-run frequency of "observed wrench > ε" events. It does not bound falls. A guarantee about falls needs the coverage-to-safety link, which is the C question. Guo et al. (NeurIPS 2026) give per-round high-probability control, and a reviewer may ask why A only targets the long-run average.

### B: asymmetric ε dynamics with a CUSUM/Page-Hinkley split and a rare-event floor that decays with clean exposure in comparable states

Open, with known pieces nearby.

- Changepoint-gated memory exists for robot dynamics learning (ARCADE, quadrotor hardware).
- Event-triggered resets exist in safe BO (ETSO).
- Localized and state-dependent online risk control exists in statistics: L-ARC (NeurIPS 2024), and Online Localized Conformal Prediction (NeurIPS 2026, snippet only).
- Two-sided and asymmetric ACI variants exist (ASACI, TAAI 2025, snippet only).
- Online CVaR conformal control for rare tail events exists (arXiv 2606.00320, snippet only).

None of these applies an asymmetric ε update to a robot's conservatism, separates transients from regime changes to decide whether ε should move, or uses a floor that decays with clean exposure in comparable states instead of wall-clock time. I found no analysis of ratchet behaviour or forgetting for such an update either. The one "exposure-window" paper (Hu 2026) uses the term for time to reach the terminal set, which is unrelated.

A reviewer would raise:

- L-ARC, as the principled version of "comparable states";
- the CUSUM and transient-change literature, e.g. arXiv 2104.04186 and 2210.17342 (snippets only);
- ARCADE and ETSO.

A reviewer may also argue that a state-dependent floor is a heuristic unless it is tied to a localized risk guarantee such as L-ARC's. The strongest version of B would derive the floor from that kind of guarantee.

### C: is "larger ε means safer" (monotone failure rate in ε) true, and does it survive sim-to-sim and sim-to-real shift? A critic monotone in ε by construction

Partially done.

The negative result is already partly published:

- Zeng & Dixit report that the ordering over CVaR α is not monotone. Smaller α helps on Brownian, Delay, Rough and Push, while α=0.25 wins on Friction and Jitter and PPO wins on Gain and Incline. On the Go2 the ordering flips between Ramp (α=0.25 succeeded 70% vs 55%) and Grass (α=0.05 succeeded 85% vs 60%).
- HORIZON (2026) reports that robustness is not monotone in the number of randomized domains.
- Dynamics Randomization Revisited and older risk-averse distributional RL work (arXiv 2005.00585, snippet only) show the best level depends on the task.
- Conformal Policy Control explicitly drops the monotonicity assumption of conformal risk control. It uses smoothness instead, which tells reviewers this assumption is recognised as fragile.

What I did not find:

- a systematic study of closed-loop failure rate against a physical disturbance budget (push magnitude or DR scale, not a CVaR level), measured both across sim-to-sim engine shifts and sim-to-real;
- a value or critic that is monotone in a robustness parameter by construction.

The closest is a monotonicity proof for predicted, not realized, tail risk in a driving MARL paper (CARGO, arXiv 2611.09139, snippet only). CCPO-style critics conditioned on a threshold do not enforce monotonicity.

A reviewer will raise Zeng & Dixit first, and the C study must be framed against it. The likely angle is that a physical budget behaves differently from a CVaR level, and that the monotonicity in-distribution, and its failure under shift, is what determines whether A's guarantee transfers. The critic that is monotone by construction is a small but apparently unclaimed piece.

### D: exploration-aware ε, briefly loosening inside a certified set to gather evidence (dual control)

Conceptually established in control; open for this instance.

- Safe dual control with a verified backstop exists: gatekeeper (ACC 2026) and Dual-gatekeeper (2026).
- So does learning-aware robust adaptive control that accounts for future shrinking of uncertainty: A-SLS (2026, Crazyflie hardware, with a quadruped whole-body-control example).
- So do exploration when a filter is infeasible (Capone et al., ICML 2025), targeted exploration for robust performance (Venkatasubramanian et al., arXiv 2301.07995, snippet only), and calibrated interpolation toward an aggressive policy (Conformal Policy Control).
- Safe BO on legged gains (Widmer et al.) and ETSO are the episodic analogues.

None of these probes a lower robustness budget of an RL locomotion policy inside a reach-avoid or certified set in order to speed up the relaxation of ε. A reviewer will cite gatekeeper, A-SLS, Capone et al., and the SafeOpt line (Widmer et al.). They will ask:

- what the information gain from a probe is, given that ACI evidence arrives from loss events that are by construction rare;
- whether probing interacts with the guarantee, since probing changes the loss process.

Of the four directions, D is the most incremental in idea and the hardest to make rigorous.

## Citations verified

All twelve given citations resolve. Corrections and caveats:

- **Widmer, Krause, Coros (CoRL 2023, 2306.07092):** the author list is incomplete. The full list is Daniel Widmer, Dongho Kang, Bhavya Sukhija, Jonas Hübotter, Andreas Krause, Stelian Coros.
- **"Sinha/Pavone Fallback-Safe MPC, CDC 2023":** the paper is "Closing the Loop on Runtime Monitors with Fallback-Safe MPC" by Rohan Sinha, Edward Schmerling and Marco Pavone, CDC 2023, arXiv 2309.08603. Schmerling is missing from the shorthand, and the title differs.
- **Xie et al. ICML 2022:** correct. The authors are Annie Xie, Shagun Sodhani, Chelsea Finn, Joelle Pineau and Amy Zhang. It is arXiv 2202.07013 and PMLR 162. The method is named SIRSA.
- **Zeng & Dixit 2510.14338:** title, authors and Go2 hardware are correct. The project page lists ICRA 2026 (snippet only; the arXiv page lists no venue). Note that it trains separate policies per α, not one network conditioned on α, and that the hardware bandit has only 3 arms. The "UCB" is Empirical-Bernstein UCB.
- **GRAM 2412.04323:** correct. The authors are Queeney, Cai, Schperberg, Corcodel, Benosman and How, and it is in RA-L.
- **Lekeufack et al. 2310.05921:** correct authors. The arXiv page lists no venue, so verify the venue before citing it as a conference paper.
- **Holzapfel, Brunzema, Trimpe 2312.08058:** correct. L4DC 2024 is confirmed as PMLR 242:1033–1045.
- **DPPO 2309.14246:** correct authors; ICRA 2024 per the project bibtex (snippet only). The acronym collides with "Diffusion Policy Policy Optimization", so spell out the title.
- **ABS 2401.17583:** correct, RSS 2024. The authors are He, Zhang, Xiao, He, Liu and Shi.
- **SA2RT 2507.08303:** correct. The title is "Keep on Going: Learning Robust Humanoid Motion Skills via Selective Adversarial Training", by Zhang et al., AAAI 2026.
- **CCPO 2310.03718:** correct. Yao et al., NeurIPS 2023; the arXiv page omits the venue.
- **Walk These Ways 2212.03238:** correct. Margolis and Agrawal, CoRL 2022 (oral).
