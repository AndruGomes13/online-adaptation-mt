# Track M status

Branch `research/headroom-m` (from `nabla-lotf` at c466c5f). Lab machines only; no Euler slot.

Updated 2026-12-21 12:50 PST. **Follow-up final.** Memo: `docs/headroom/m.md` (section "Follow-up: three training
seeds per frozen controller"); results: `docs/headroom/m-results/seeds_*.json`.

- RMA students of seeds 43 and 44 and the privileged bases `priv/s{42,43,44}` on ice and mud, noisy late readings and
  exact state: no verdict changes. Ice stays supported, frozen RMA is the weakest policy there on all three seeds,
  and on mud the frozen controllers fall 14-31% (7-10% with exact state).
- `priv/s42` (e70240b9, RWM-U phase 1) is not the plain privileged PPO used in the first pass (425a2567); seeds 43
  and 44 exist only in the RWM-U recipe, so the memo shows both.
- Nothing of mine is running on any host. My directories `~/repos/oamt-headroom-m` stay on Prometheus and Andromeda
  (the headroom-next session uses the Andromeda one). No sand from me: that session owns it.
