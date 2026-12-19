# Hardware validation plan for the safe-ε results

Written by the independent review session and edited here. It complements `hardware_protocol.md`, which maps the handoff's demos to their sim rehearsals.

Simulation can't answer what this plan answers: whether the orderings and tuner results found in simulation hold on a real ANYmal-class robot. Run the steps in this order. Each step decides whether the next one is worth doing, as the handoff asks: an ε-sweep of real failure rates comes before any tuner.

## 0. Setup

- **Policies.** Export them with `oamt-eval export` (`experiments/safe_eps/deploy_check.py` checks the exported loop and its timing):
  - force budget: the fixed-ε PhysX random-friction family at ε 0, 0.5 and 1 (seed 42);
  - friction range: the DR fixed pair (`dr_fix0`, `dr_fix1`);
  - the hybrid + probing tuner (0.16 s persistence) and the low-friction detector (`detector.pt`).
  A full control step (actor + tuner) costs 0.04 ms on a CPU.
- **Rig.**
  - A safety gantry or harness that catches without carrying load. Count a fall as the harness taking weight, or the base below 0.25 m.
  - A calibrated push source: a pendulum impactor, or a pull cord with an inline load cell. It must be able to give 0.1–0.3 s shoves and steady pulls of 1–6 s, up to 200 N.
- **Grounds.**
  - rigid floor;
  - a low-friction sheet (wetted PTFE or HDPE; measure μ with a sled test, aim for 0.2–0.3);
  - a foam mat.
- **Logging.** Joint torques and velocities (energy = Σ|τ·q̇|), base state, foot contacts, the load-cell force, and the tuner's ε and observer estimate.

## 1. ε-sweep: does ε order safety on the real robot? (handoff direction C)

- **Cells.** Each fixed policy × push level (0, 0.5, 1.0 of 200 N) × ground (rigid, low-friction), walking at 0.5 m/s.
- **Sample size.**
  - In simulation, ε=0 vs ε=1 at levels 1.0–1.25 gave 0.57 vs 0.09 falls on flat ground (at level 1.0 alone: 0.42 vs 0.03). About 10 trials per cell detect a gap that large (exact test, one-sided p < 0.05).
  - On low friction the expected gaps are small (0.12 vs 0.03), so use 30 or more trials there, or report it as exploratory.
- **Pass.** Falls decrease with ε on rigid ground at level ≥ 0.5.
- **Watch for:**
  - **A reversal on the low-friction sheet.** In simulation, only Newton-trained ε=1 reversed. A hardware reversal by the PhysX-trained ε=1 would be new.
  - **The cost:** energy per metre and top speed. In simulation, force-ε=1 used up to +72% power; DR-ε=1 used about the same energy.

## 2. Observer check

- Compare the momentum observer's estimate with the load cell under steady pulls and shoves, standing and walking.
- **Pass:** less than 15% of no-force samples above 60 N. In simulation it was 0.5% on PhysX and 23% on Newton; the hardware rate decides whether a bare binary switch is usable at all.
- **Set from this step:** the tuner's `force_slack` from the measured noise, and the persistence from the longest false spike, which must stay below about 0.15 s.

## 3. Tuner comparison (directions A and B)

- **Only if step 1 shows ordering and step 2 passes.** Drive the fixed family with:
  - fixed ε=1;
  - the binary switch (60 N or near miss → ε=1 for 3 s);
  - hybrid + probing with 0.16 s persistence.
- **Protocol:** 2 min walks on rigid ground with random shoves, of which 20% exceed the budget (250 N, 0.3 s), and one steady 100 N pull.
- **Metrics:** falls; energy per metre (expect about 10–25% below fixed ε=1, depending on the family's training seed); time over budget, from the load cell; false tightenings during calm stretches.
- **Expected from simulation:** equal safety; about 8 false alarms per run for binary vs fewer than 1 for the persistent hybrid; binary over budget in 7–14% of steps vs 1–2% for the hybrid.

## 4. Low-friction gate

- Walk from rigid ground onto the low-friction sheet with the tuner on, gate off and gate on.
- **First** record 10 crossings with no gate, to check the detector's TPR / FPR on real proprioception. Expect a drop from simulation's 0.995 / 0.016. Fine-tune it on these recordings if needed.
- The gate matters only if step 1 finds the ε=1 policy unsafe on the sheet. Otherwise report it as an energy-only result: on the seed-43 Newton pair it saved energy without changing falls.

## 5. What would change the conclusions

- **Ordering fails on rigid ground (step 1).** Then the core premise fails on hardware, and that is the paper (handoff direction C).
- **The observer is too noisy (step 2).** Then the binary switch is unusable, and the hybrid's persistence is necessary, not optional.
- **The conditioned policies.** Their knob was compressed (force ε) or inverted (DR ε) in simulation. Test one on hardware only to check that finding; don't build a tuner on it.
