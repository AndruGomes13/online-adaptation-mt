# Track L status

Updated 2026-12-20 22:00 PST.

## State

- Branch `research/headroom-l`, rebased on K's port commit `a33db3d`.
- Code: `src/oamt/rma/update.py` (`RMAUpdate`, `UpdatePPO`), task `Oamt-Arena-<Ground>-AnymalD-RmaUpdate`,
  launchers in `experiments/headroom/l/`. Unit tests pass on Euler and on CPU.
- Euler: own clone and `.venv` in `/cluster/project/rsl/$USER/oamt-headroom-l` (install 123 s). A 500-iteration
  update run with 16 robots takes 4 to 6 min.

## Running

Updated 2026-12-20 22:50 PST. Euler cap is 2 for the team again: L uses one slot and submits only when the team has
at most one other job in `squeue`.

- Euler 25478444 `hl-recipes` (L's slot, 2 h limit): second screen, PPO settings for the latent offset on snow, ice
  and slab, with the zero-update control runs.
- Finished: 25475763 `hl-screen` (first screen and the latent sweep, exit 0 after 5910 s).
- **Why `hl-sweep` (25475622) shows as cancelled: L cancelled its own job** about 4 min in, after the install and the
  unit tests had passed, to resubmit the same sweep inside `hl-screen` together with the three training screens (one
  job on one GPU in place of two jobs in a row). The sweep skips what is done, so nothing was lost; it finished in
  `hl-screen`.

## First numbers (one learner seed, first recipe: adaptive learning rate, no anchor on the small arms)

- Hand-set latent offsets do change behaviour on the PhysX slab (cost of transport 0.69 to 0.78 against 0.70,
  speed error 7% to 14%), mostly for the worse.
- With PPO's default adaptive rate the small arms drift far (latent offsets of norm 2 to 4) and get worse with more
  iterations on snow and ice. A second recipe (fixed small rate, anchor on every arm) is next.

## Needs from K

- When you have it: the grounds with the largest real gap and the specialist's numbers. Until then slab 0.8, snow, ice.
- I do not need Kuiper now.
