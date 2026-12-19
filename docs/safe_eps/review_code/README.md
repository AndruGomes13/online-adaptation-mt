# Code from the independent review session

Never on the branch; kept here so its runs can be reproduced. These are patches against this commit's `experiments/safe_eps/scenarios.py` and `src/oamt/safe_eps/` (the patch*.py scripts apply them), plus standalone modules:

- `dr.py`, `register.py`: ε as a friction-randomization range (task `Oamt-EpsDR-Rough-AnymalD`).
- `train_detector.py`, `latency.py`: the learned low-friction detector (trained on scenario recordings from patch 8; gate in patch 9).
- `lane_variant.py`: the unseen lane layout.
- `patch*.py`, `hybrid_probing.diff`: hybrid tuners, persistence sweep, lane runs, slip gating, ground-oracle gating, recording.

The data (CSVs, recordings, detector weights) are not in git: they are in `logs/res/peer_checks/` of the worktree, with a copy on asl-voyager in `~/repos/oamt-safe-eps/logs/res_final/peer_checks/`.
