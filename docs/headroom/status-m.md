# Track M status

Branch `research/headroom-m` (from `nabla-lotf` at c466c5f). Lab machines only; no Euler slot.

Updated 2026-12-21 12:30 PST. Memo final (`docs/headroom/m.md`); a follow-up on training seeds is running.

- Follow-up: frozen RMA students of seeds 43 and 44 and the privileged-critic bases `priv/s{42,43,44}` (from K's
  `logs/ck`) on the ice and mud arena evals, noisy late readings and exact state. Running on **Prometheus GPU 0**
  (`q5.sh`), about 2 hours. No sand: the headroom-next session owns it.
- `priv/s42` (SHA256 e70240b9, RWM-U phase 1) is not the file I used before as privileged PPO (425a2567, plain PPO
  with the privileged critic, seed 42). Seeds 43 and 44 exist only in the RWM-U recipe, so I evaluate all three of
  those and keep the earlier file as a fourth.
- Andromeda: nothing of mine is running; my directory stays for the other session.
