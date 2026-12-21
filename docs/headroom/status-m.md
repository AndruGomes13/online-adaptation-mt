# Track M status

Branch `research/headroom-m` (from `nabla-lotf` at c466c5f). Lab machines only; no Euler slot.

Updated 2026-12-21 08:45 PST.

- Host now: **Andromeda GPU 0** (`~/repos/oamt-headroom-m`), one job at a time (`q3.sh`, then `q4.sh`). Prometheus
  is free. Another session's queue (`~/repos/oamt-headnext-m`, not mine) waits behind mine on Andromeda.
- Done, noisy and 20 ms late readings, targets / falls: ice start 1.70 / 52%, loop round 1 1.96 / 40%, RMA 0.85 / 51%,
  privileged PPO 1.49 / 60%; mud start 1.15 / 0%, loop round 3 1.85 / 0%, RMA 2.23 / 26%, privileged PPO 2.06 / 16%;
  deep sand start 2.00 / 2%, loop round 3 4.25 / 0%, RMA 4.12 / 23% (48 episodes).
- Loop from the privileged PPO (new critic): ice 1.49 / 53% to 2.08 / 41%; mud no gain in targets, falls 14% to 8%.
- Running: privileged PPO on sand (4 batches, until about 11:20), then the README's old ice rows on the fixed ice.
- Sand costs 40 min per batch of 6 episodes on a 5090 (not per policy), 2.6 h on the TITAN RTX.
- Needs from K or L: nothing.
