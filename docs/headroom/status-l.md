# Track L status

Updated 2026-12-20 20:45 PST.

## State

- Branch `research/headroom-l`, still on `main` (1646e36). Waiting for K's "Port arena training tasks" commit and
  `docs/headroom/euler.md`; I rebase onto the port commit when it exists.
- Done, CPU only: `src/oamt/rma/update.py` (`RMAUpdate`, `UpdatePPO`), `tests/test_rma_update.py` (18 tests),
  `experiments/headroom/update_export.py`. The export of the start controller built from
  `rough/random_rma/model_999.pt` gives bit-identical actions to the stored export (SHA256 2610de43...) on random
  inputs.
- Prepared, untested until the port is in: `src/oamt/tasks/anymal_d/rma_update.py` (runner config).

## Running

Nothing.

## Needs from K

- **Need a slot** on Euler, from when the port commit is announced: first a 1 h install job for
  `/cluster/project/rsl/$USER/oamt-headroom-l`, then training and evals in jobs of 4 h or less.

- The port commit and `euler.md`.
- One of the two Euler slots once the environment works there. I will check `squeue` before each submission.
- The lab GPU we share only if Euler is not usable; I will name host and GPU here before using it.
- When you have it: the two or three grounds with the largest real gap and the specialist's numbers. Until then
  I use the dry slab (0.8), snow and ice.
