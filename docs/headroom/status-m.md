# Track M status

Branch `research/headroom-m` (from `nabla-lotf` at c466c5f). Lab machines only; no Euler slot.

Updated 2026-12-21 12:00 PST. **Track M is finished.** Memo: `docs/headroom/m.md`; results: `docs/headroom/m-results/`.

- H3 per ground: ice supported, deep sand contradicted (frozen privileged PPO 4.62 targets against 4.25 adapted),
  mud mixed (frozen controllers match the targets but fall 16-26%).
- Nothing of mine is running. Andromeda GPU 0 and Prometheus are free of my jobs; my directories
  `~/repos/oamt-headroom-m` stay on both hosts (another session's queue uses the Andromeda environment).
- For K and L: `oamt-bench-ck/rough/random_ppo/model_1499.pt` is the privileged-critic PPO of seed 42. Sand costs
  40 min per batch of 6 episodes on a 5090.
