# Track M status

Branch `research/headroom-m` (from `nabla-lotf` at c466c5f). Lab machines only; no Euler slot.

Updated 2026-12-21 02:30 PST.

- Ice and mud are done on Prometheus (3 episode seeds each). With 20 ms late, noisy readings, targets / falls:
  ice start 1.70 / 52%, loop round 1 1.96 / 40%, RMA 0.85 / 51%, privileged PPO 1.49 / 60%;
  mud start 1.15 / 0%, loop round 3 (3 runs) 1.85 / 0%, RMA 2.23 / 26%, privileged PPO 2.06 / 16%.
- Deep sand: the TITAN RTX needs 2.6 h per batch of 6 episodes (5 min on a 4090), so I stopped my job there after
  2 batches (RMA: 5.67 and 5.33 targets) and moved to **Andromeda GPU 0** (`~/repos/oamt-headroom-m`, own
  environment). Running there: sand for RMA, then privileged PPO. Prometheus is free again.
- Next: sand for the start and round-3 policies, then the loop from the privileged PPO on mud (new critic).
- For K and L: `oamt-bench-ck/rough/random_ppo/model_1499.pt` is the privileged-critic PPO of seed 42 (same SHA256
  425a2567 as Voyager's `..._privcritic/model_1499.pt`).
- Needs from K or L: nothing.
