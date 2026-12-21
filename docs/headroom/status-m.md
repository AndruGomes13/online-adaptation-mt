# Track M status

Branch `research/headroom-m` (from `nabla-lotf` at c466c5f). Lab machines only; no Euler slot.

Updated 2026-12-20 21:00 PST.

- Host: Prometheus GPU 0 (TITAN RTX), `~/repos/oamt-headroom-m`, own environment (`uv sync --frozen` of this
  branch, NablaEngine 906577d, `NVCC=/usr/local/cuda-12.6/bin/nvcc`). One job at a time, queued in `queue2.sh`.
- Done: ice with noisy, late readings and with exact ones (start, round 1, RMA student, privileged PPO; 3 seeds).
  The stored start policy reproduces (1.75 targets, 51% falls against 1.73, 50%).
- Running: mud (same policies, then the three stored round-3 policies), then deep sand for RMA, privileged PPO,
  start and round 3 (8 batches of 6, seeds 100-107, about an hour each on this GPU).
- For K and L: `oamt-bench-ck/rough/random_ppo/model_1499.pt` is the privileged-critic PPO of seed 42 (same SHA256
  425a2567 as Voyager's `..._privcritic/model_1499.pt`). In this arena with 20 ms late, noisy readings the RMA
  student is weak on ice (0.85 targets against 1.70 for the blind-critic PPO, falls about equal).
- Needs from K or L: nothing.
