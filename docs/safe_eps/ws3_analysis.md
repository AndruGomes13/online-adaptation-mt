# Workstream 3: does the conformal bound survive the rare-event mechanism?

The tuners are in `src/oamt/safe_eps/tuner.py`. Notation: one robot, control steps t = 1..T, the applied budget ε_t ∈ [ε_min, ε_max] (range B = ε_max − ε_min), the loss ℓ_t ∈ {0, 1}, the target α and the step η.

## Plain conformal (ACI)

The update is λ_{t+1} = clip(λ_t + η(ℓ_t − α)). If the upper clip never removes a positive step, then λ_{T+1} − λ_1 = η Σ_t (ℓ_t − α) − (what the lower clip removed). The lower clip only removes negative steps, so

  (1/T) Σ_t ℓ_t ≤ α + (B + η) / (η T).

The bound needs no assumption on how losses are generated, so it holds in closed loop even though ε changes the gait. The one condition is the "safe value": at λ = ε_max, a step with ℓ_t = 1 must not happen or must not matter. Two things break it here:

- **A disturbance above the whole budget** (|F| > ε_max · F_max) gives ℓ_t = 1 at ε_max. The bound then degrades by the share of such steps. The scenarios' level 1.25 cells and the rare 200 N shoves at ε = 1 are this case.
- **A near miss at ε_max.** The loss also counts margin < 0.5. If the robot has near misses even at ε_max (soft or slippery ground), that is the same failure. This one depends on the policy, not on the observer.

The bound is on the *loss* frequency: the observed force above the budget, or a near miss. It is not a bound on falls, and not on the true force: the observer's lag (time constant 1/K = 40 ms) and its noise sit between the two, so the rate of true exceedances can be higher, mostly at push onsets. The scenario tables report both (`loss` for the observed, `F>ε` for the true force).

## The transient/persistent split (deferred losses)

Outside a CUSUM alarm, a loss's η goes into a debt D_t instead of into λ. Clean steps pay the debt (ηα each) before they relax λ. An alarm moves D into λ at once, and any debt above the cap D_max spills into λ immediately. By construction every step adds η(ℓ_t − α) to λ_t + D_t, exactly as the plain update adds it to λ (see `RareEvent.update_level`; the test `test_the_deferred_update_keeps_the_conformal_bound` checks it). So

  λ_{T+1} + D_{T+1} − λ_1 − D_1 = η Σ (ℓ_t − α) − (clip removals),

and since 0 ≤ D ≤ D_max:

  (1/T) Σ ℓ_t ≤ α + (B + η + D_max) / (η T).

**Cost:** one extra D_max/(ηT). With D_max = 0.3, η = 0.02 and T = 6,000 steps (2 min at 50 Hz), that is +0.25 percentage points. What the split buys is that a lone shove no longer raises ε. It only delays the next relaxation, by the time clean steps need to pay for it (1/α = 20 clean steps per loss step).

**What would have broken it:** simply dropping the gated-out losses, which was the first version. The relaxation then continues through losses that never count, and the loss rate settled at 5.3–6.0% against a 5% target in the reviewer's harness. Deferring instead of dropping is the fix.

## The rare-event floor

The applied budget is ε_t = max(λ_t, φ_t), where the floor φ_t = ε_max · exp(−E_b(t) / τ) decays with the clean time E_b spent in the current state bin b (commanded speed × foot slip) since the last severe event.

- The loss is judged at the applied ε_t. A higher ε can only remove the "force above budget" part of the loss, so with a floor the force-exceedance part of Σℓ never rises. The recursion on λ (and D) is unchanged, so **the bound still holds** for the losses the tuner actually sees.
- **What the floor costs:** while φ_t > λ_t, the losses are low and λ keeps relaxing underneath (down to ε_min). When the floor finally decays, ε drops to the low λ at once, a burst of losses follows, and λ climbs back. The bound absorbs this burst, but it is a real transient. The scenario runs measure it as violations right after the floor releases.
- **The near-miss part of the loss need not be monotone in ε:** the policy at a high interpolated ε may have more near misses (Workstream 1 measures exactly this). If so, the floor can *add* losses. The bound still holds, because it never assumed monotonicity, but "the floor is conservative" is then not guaranteed.
- **The floor's decay is not wall-clock:** it only advances with clean steps in the same bin. A robot that never returns to the speed or slip bin where the event happened keeps that bin's floor. This is intended (no forgetting without evidence), but it can hold ε high indefinitely in a rarely visited bin: the ratchet the floor is meant to avoid, moved from time to state space. Severe events need persistence (margin < 0.25, or force > ε_max for 0.1 s), so a single glitch cannot set the floor.

## Probing (Workstream 4)

A probe that finishes clean lowers λ by `accept · depth` (0.1 with the defaults). These downward jumps J_k enter the recursion with the wrong sign:

  (1/T) Σ ℓ_t ≤ α + (B + η + Σ_k J_k) / (η T).

A probe starts at least 4 s after the last one and lasts 1 s, so at most one accepted jump every 5 s: Σ J_k / (ηT) ≤ (0.1 / 5 s) / (η · 50 Hz) = 0.02. **Probing can raise the long-run loss rate by up to 2 percentage points** over the target with these settings. That is the price of relaxing faster than ηα per step. A guarantee-preserving variant would book each accepted jump as debt (as above), which removes the speed-up. The trade-off is measured, not assumed, in the `relax` scenarios.

## Summary

| mechanism | long-run loss bound | what breaks it |
|---|---|---|
| conformal | α + (B + η)/(ηT) | a loss at ε_max (force above the whole budget, or a near miss even at ε_max) |
| + deferred split | α + (B + η + D_max)/(ηT) | dropping instead of deferring losses (first version) |
| + floor | unchanged | nothing in the bound; a burst of losses when a floor releases over a relaxed λ |
| + probing | α + (B + η + ΣJ)/(ηT) | accepted probes, up to +2 points here |

None of these bounds is on falls. Falls are measured.
