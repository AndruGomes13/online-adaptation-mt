# Hardware demos: protocol and what the simulation already rehearses

See also `hardware_plan.md`: the validation order, sample sizes and pass criteria.

The handoff lists quadruped demos for "later". None was run: no robot was available to this work. This file states what each demo needs and which sim scenario rehearses it, so a hardware session can start from it.

## What carries over

- **Policy:** the conditioned ANYmal-D policy, or the fixed-ε family. The conditioned policy exports to TorchScript with `oamt-eval export`; it has 49 inputs, ε last. The family members export the same way.
- **Tuner and observer:** `src/oamt/safe_eps/tuner.py` and `observer.py` are plain torch with no Isaac Lab dependency. The deployment loop runs at 0.04 ms per step on an M3 Pro CPU (`experiments/safe_eps/deploy_check.py`).
- **What changes on hardware:**
  - **Contact force.** The observer's input in sim is the exact contact force. On the robot it comes from foot force sensors, or from joint torques through the leg Jacobians: F_foot = −(Jᵀ)⁻¹ (τ − τ_gravity − τ_dynamics). Expect noise of the order of the 30 N case in FINDINGS. Set `ConformalCfg.force_slack` from a calm-standing recording, at about twice the observer's standard deviation.
  - **Momentum.** Sum body masses × body velocities from the state estimator. The base velocity estimate's error goes straight into the residual, so low-pass with the same gain, 25/s.
  - **Margin.** Tilt from the IMU and base height above the feet from kinematics; this ports directly.
- **Backstop:** ε_max for 1 s whenever the margin drops below 0.25. On hardware, add the robot's own recovery controller under it.

## Demos

| demo | sim rehearsal | result in sim | on hardware, measure |
|---|---|---|---|
| mid-run terrain change (foam mat, ramp, low-friction patch) | `ws2_lane` (rigid → soft → μ 0.25 → rigid → 15% ramp → plateau) | no falls for any tuner; conformal's ε relaxes from 1 to 0 by the slippery segment and never rises on soft, slippery or ramp ground, because the observer sees no external force there | ε(t) against the segment, margin, falls. Expect no tightening: ε is a force budget, and terrain is not an external force |
| payload added or dropped | `payload` (100 N) and `hard_payload` (150 N over pushes) | conformal tightens within 0.1–0.3 s and holds ε at the load (0.49–0.51 for 100 N), then relaxes back to 0 about 10 s after the drop | the time from load to ε ≥ load/200 N, the ε level held, relaxation after the drop |
| shove tests | `push_train`, `hard_push`, and the rare 250 N shoves | conformal re-tightens slowly to intermittent shoves (6–10 s), binary in 1–2.5 s; only a floor or a high ε survives 250 N shoves (in family mode) | shove force (measured pole or impulse), ε before and after, falls, re-tighten time |
| ε(t) tightening and relaxing back | every trace in `logs/res/an_scen/trace_*.png` | as above | the same plots from logged data |

## Procedure (per demo)

1. **Calm baseline:** 2 min of standing and 2 min of walking at 0.5 m/s. Log the observer residual and set `force_slack`.
2. Run each demo 10 times per tuner: fixed ε = 1, conformal, the floor with 0.25 s persistence, and binary. Use the same operator and the same push device.
3. **Log at 50 Hz:** ε, the observed force, the margin, the backstop, the commanded and measured velocity, and joint power.
4. **Safety:** a tether or gantry for the shove tests, an operator e-stop, and the recovery controller under the backstop.

## What the simulation says to expect

On the ANYmal-D, a high ε cost little in tracking, but the ε = 1 policy used 4–72% more joint power than the ε = 0 policy (see FINDINGS, "Cost of ε"), and switching between separately trained policies recovered about 25% of the energy at equal falls. So a hardware demo should report power or energy along with falls, or it will show no benefit from relaxing ε.
