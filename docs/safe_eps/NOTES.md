# Safe online adaptation of a robustness budget ε: notes

Dec 2026, ANYmal-D, simulation only (PhysX for training, Newton for shift tests). The full write-up with every table, and all the code this branch no longer carries, are at the git tag `safe-eps-archive` (`docs/safe_eps/FINDINGS.md` there).

## The idea

Train a locomotion policy that reads a robustness budget ε. Start a robot at the safest ε, relax ε online while a safety signal allows, and tighten it fast after disturbances, with a conformal (ACI) update for a long-run violation guarantee.

Two kinds of ε were tried:

- **Force budget:** the external force on the base is at most ε × 200 N, about 0.4 of the robot's weight. This is what the branch implements.
- **Friction range:** ε scales the width of the friction randomization. Its code is only in the archive.

Two ways to realise "a policy with a knob" were compared:

- one ε-conditioned network;
- a family of five separately trained fixed-ε policies, switched online.

## Verdict

**Not worth pursuing in the form the handoff proposed.** Online tuning never beat "always run the most robust ε" on safety. The only gain is energy, and only with a family of separate policies.

## What clearly does not pan out

- **One ε-conditioned network as the knob.** Under the force budget its falls are ordered by ε, but compressed: from ε = 0 to 1 its fall rate drops 1–8 points on the PhysX grounds, against 13–35 points for the separately trained pair. Under the friction-range budget it gets *less* safe on ice as ε rises. Both hold in two training seeds. A tuner has little to turn.
- **Online tuning for safety.** No tuner ever beat fixed ε = 1 on falls; the best only matched it.
- **The plain conformal tuner (direction A as stated).** Its bound holds (observed violations ≤ 5%), but it re-tightens too slowly: it falls 26–42 of 72 times under rare 250 N shoves, where a simple trigger falls 0–1.
- **The UCB bandit (Zeng & Dixit-style).** It was the worst tuner (19–20 of 72 falls in hard scenarios).
- **The rare-event "floor" with memory (direction B).** The protection came from reacting fast to an over-budget force, not from memory: a binary switch with a 3 s hold did as well at a quarter of the ε. The CUSUM split added nothing. The floor's memory also ratchets on false alarms unless the trigger needs about 0.25 s of persistence.
- **Probing to relax faster (direction D).** It relaxes 1.4–2.6× faster within the 2-point bound, but alone it falls more under rare shoves (22–33 of 72, against 26 for conformal; 18–22 of 24 in the exploit scenario). Added to the persistent trigger it saves only 1–2% more energy.
- **One round of adversarial training (RARL-style, evolution-strategies adversary).** The retrained robot resisted its adversary, but a fresh adversary trained against it exploited it worse than the original was exploited: the retrained policy's worst case was worse on all five grounds, with both adversaries trained 80 generations.
- **A monotone-in-ε safety head.** Same accuracy as a plain one; with this data it never binds.

## What might be useful (honest ratings)

1. **The negative results about ε-conditioning (direction C).** *The most solid result, moderately novel.*
   - Separately trained ε policies are ordered by safety: the five rank perfectly on 6 of 10 grounds (Spearman −1, p = 1/120 by chance) and nearly so on 2 more (−0.9). The second seed reproduces this.
   - The exceptions are low friction. Slippery PhysX ground (μ 0.2) is unordered in both seeds (ρ −0.4, −0.3). MuJoCo-Warp ice is unordered too (ρ 0.0, −0.3; in seed 42 partly one unusual ε = 0 policy and the solver's sliding-feet artifact). On Kamino ice the trend is significant in both seeds (z −2.5, −2.4), but the middle members (ε 0.25–0.5) fall most.
   - The conditioned network is ordered too, but compressed (above).
   - Zeng & Dixit already showed non-monotone risk orderings, so this extends them rather than being new.
   - It is cheap to finish: a third training seed and a clean figure.
2. **Energy-saving switching between separately trained policies.** *Real but incremental, and it hinges on hardware.*
   - With the force budget, the ε = 1 policy uses 4–72% more joint power and loses top speed (tracking error 0.43–0.63 vs 0.26–0.33 m/s at 2 m/s).
   - Switching between the five policies with the best tuner, conformal plus a fast over-force trigger that must persist 0.16 s, matched ε = 1's falls (0–2 of 312 per family seed) at 10–25% less energy. It also kept the conformal bound (observed loss about 1% averaged over the 13 scenarios, at most 4% in any one, against the 5% target) and did not over-react to false alarms.
   - Re-run after the cleanup, on the new stack (Isaac Lab main, #64), with the same seed-42 checkpoints: 1 of 312 falls, 12–30% less energy than ε = 1 per scenario. This matches the archive.
   - A bare binary switch is as safe and 0–5% cheaper with a perfect force estimate, but has no bound and degrades badly when the estimate is noisy.
   - With the friction-range budget, ε = 1 costs no energy, so this result depends on which ε you use.
   - Worth pursuing only if a hardware check shows the robust policy really costs energy on the robot.
3. **Low-friction ε-ordering breaks, and a learned detector fixes the resulting falls.** *Promising, but thin evidence.*
   - Policies trained on Newton (MuJoCo-Warp) at ε = 1 fall much more on low friction than at ε = 0, in two seeds and on all three solvers. PhysX-trained policies hold their ordering.
   - There, every ε-raising tuner, and the ε_max fallback itself, turns slips into falls: 10–15 of 24 against 0 for ε = 0.
   - A small detector of low friction, trained on the policy's own observations, cut those falls to about the safe policy's level when gating ε to 0. At the trained friction (μ 0.25) it gave 0 of 24 on unseen eval seeds. At μ 0.15, and on an unseen lane layout with μ 0.2 / 0.3, the ungated tuner's 23 of 24 dropped to 10 (fixed ε = 0: 11 and 16). On an unseen policy pair there were no falls to prevent, only energy to save.
   - All on one terrain course and one robot, so treat it as a lead, not a result. The detector's code is only in the archive (`docs/safe_eps/review_code/`).
4. **Infrastructure worth keeping.** The momentum observer of the external force, the force-budget command term, and the closed-loop scenario runner with energy and violation metrics. A Newton note: there, contact-sensor forces don't match the momentum change, so the observer is badly noisy (23% of no-force samples above 60 N).

## Bug found along the way

Isaac Lab sensors keep float32 timestamps. After about 60 s of episode time the contact sensor skips physics steps, and its history goes stale. The fix is `update_period = 0`; the evaluation tasks here set it. Other long evaluations in the repo may be affected.

## If you pick this up again

1. **Run the hardware ε-sweep first.** Do falls drop with ε on the real robot, and does ε = 1 cost energy there? With 10 trials per cell on rigid ground the simulated gap (0.57 vs 0.09 falls at push levels 1.0–1.25) would be detectable; low friction needs 30 or more. If the ordering fails on hardware, that is the paper.
2. **Check the force estimate** against a load cell. Set the tuner's slack and the trigger's persistence (above the longest false spike, below the shortest dangerous push, 0.1–0.15 s here) from it.
3. **Only then compare tuners on hardware:** fixed ε = 1, binary, and conformal plus the persistent trigger.

## Related work (checked Dec 2026)

- **A (conformal tuner on a physical budget):** partially done; the full combination looked open.
  - Conformal Decision Theory (Lekeufack et al., arXiv 2310.05921).
  - Shi & Jones 2025: MPC with an adaptive disturbance bound.
  - Huang et al. 2023: conformal switching on a quadruped.
  - Zeng & Dixit 2025 (arXiv 2510.14338): a UCB bandit over separately trained CVaR policies, Go2.
- **B (rare-event-aware ε):** open. Nearby: L-ARC, ARCADE, ETSO (Holzapfel et al., arXiv 2312.08058).
- **C (does ε order safety):** partially done; Zeng & Dixit report non-monotone orderings.
- **D (probing):** established in control (gatekeeper, A-SLS), open for RL locomotion.

## Where things are

- **Code on this branch** (only what the useful results need):
  - `src/oamt/safe_eps/`:
    - the force-budget command term (`disturbance.py`);
    - the observer and margin (`observer.py`, `signals.py`);
    - the tuners (`tuner.py`: fixed, conformal with an optional trigger, binary, oracle);
    - the tasks and the lane.
  - `experiments/safe_eps/`:
    - the ε × push-level sweep (`sweep.py`, `run_sweeps.sh`, `analyze_sweep.py`);
    - the closed-loop scenarios (`scenarios.py`, `analyze_scenarios.py`);
    - the cost without pushes (`cost_eval.py`, `analyze_cost.py`).
  - Tests: `tests/test_safe_eps.py`, which run without Isaac Lab.
- **Only at the tag `safe-eps-archive`:**
  - the bandit, rare-event and probing tuners;
  - the adversaries and RARL training;
  - the safety head and the observer diagnostics;
  - the friction-range ε and the low-friction detector (`docs/safe_eps/review_code/`).
- **Data and checkpoints** (not in git):
  - the worktree's `logs/res/` and `logs/ck/`, with copies on asl-voyager in `~/repos/oamt-safe-eps/logs/{res_final,ck}`;
  - the review session's runs in `logs/res/peer_checks/`.
  - The review session's checkpoints, in `~/repos/oamt-eps-check/logs/rsl_rl/anymal_d_eps_rough/`:
    - asl-andromeda: `*_dr_cond`, `*_dr_fix0`, `*_dr_fix1`, `*ffn_fix0_s43`, and a copy of `*ffn_fix1_s43`;
    - asl-telesto: `*ffn_fix1_s43`, `*_dr_cond_s43`;
    - asl-vega, under `/mnt/Storage1/andreg/repos/oamt-eps-check`: `*ffp_fix0`, `*ffp_fix1`.
    Their `.venv` was removed; `uv sync --frozen` restores it.
  - All checkpoints were trained on the Isaac Lab 3.0 / Newton 1.6 stack, before #64.
- **The numbers above come from the archived code.** The cleanup changed it in ways that can move them slightly:
  - In family mode, the tuner now judges its loss against the ε of the policy acting. The archive judged it against the tuner's own, lower ε.
  - The requirement is now the push level plus the payload. The archive used the larger of the two.
  - A payload or level change now acts in the same step. The archive applied it one step late.
  - The scenario tracking error uses each scenario's own length. The archive used 60 s for `hard_steps`, which is 80 s.
  - In training, a push in flight now ends when a resampled ε no longer allows it. The archive let it run out, so the training task differs slightly from the one behind the checkpoints.
  - The binary tuner's `backstop_rate` now counts every step it holds ε_max, not only the steps its trigger fires.
  - `runs.csv` and the cost CSVs now carry `duration` and `energy_j`/`mass_kg`, which the analyses need. Re-analyse archived CSVs with the archive's scripts.
  - Labels were renamed: the scenario `adversarial` is now `exploit`, and the tuners `hybrid` / `hybrid_persist` are now `conformal_trigger` / `conformal_persist`.
- **Reproduce:**
  - training: `uv run oamt-train --task Oamt-Eps-Rough-AnymalD --num_envs 4096 physics=ovphysx`; a fixed ε adds `env.commands.eps.eps_range=[e,e]`;
  - sweep: `experiments/safe_eps/run_sweeps.sh <gpu> <out> physx cond=<ckpt> fix0=<ckpt>@0.0 …`, then `analyze_sweep.py`;
  - scenarios: `scenarios.py <out> --set all --family fix0=<ckpt>@0.0 …` (or a conditioned checkpoint after `<out>` instead of the family) (sets: moderate, rare, hard, all, lane), then `analyze_scenarios.py`;
  - cost: `cost_eval.py Oamt-Eps-Eval-Flat-AnymalD <out.csv> fix0=<ckpt>@0.0 … --command 1.0,0,0`, then `analyze_cost.py`.
