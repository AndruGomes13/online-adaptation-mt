# Track L status

Updated 2026-12-20 22:00 PST.

## State

- Branch `research/headroom-l`, rebased on K's port commit `a33db3d`.
- Code: `src/oamt/rma/update.py` (`RMAUpdate`, `UpdatePPO`), task `Oamt-Arena-<Ground>-AnymalD-RmaUpdate`,
  launchers in `experiments/headroom/l/`. Unit tests pass on Euler and on CPU.
- Euler: own clone and `.venv` in `/cluster/project/rsl/$USER/oamt-headroom-l` (install 123 s). A 500-iteration
  update run with 16 robots takes 4 to 6 min.

## Running

- Euler 25475763 `hl-screen` (L's one slot, 4 h limit): first screen of the five arms on slab 0.8, snow and ice,
  learner seed 8401, eval seed 8101, and the hand-set latent sweep on the PhysX slab. All four in one job on one GPU.

## First numbers (one learner seed, first recipe: adaptive learning rate, no anchor on the small arms)

- Hand-set latent offsets do change behaviour on the PhysX slab (cost of transport 0.69 to 0.78 against 0.70,
  speed error 7% to 14%), mostly for the worse.
- With PPO's default adaptive rate the small arms drift far (latent offsets of norm 2 to 4) and get worse with more
  iterations on snow and ice. A second recipe (fixed small rate, anchor on every arm) is next.

## Needs from K

- When you have it: the grounds with the largest real gap and the specialist's numbers. Until then slab 0.8, snow, ice.
- I do not need Kuiper now.
