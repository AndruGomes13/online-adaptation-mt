#!/bin/bash
# Fourth job: whatever the third left (it skips what is done), then the evals of the ceiling runs and the
# gradient-free latent search.
set -uo pipefail
E=experiments/headroom/l
bash $E/third.sh
big='POLICY_ARGS="--iterations 50 150 299 --robots 1024"'
bash $E/parallel.sh \
    "bash $E/search.sh ice 8101 8401 8402 8403; $big bash $E/evaluate.sh ice 8101 big" \
    "bash $E/search.sh snow 8101 8401; $big bash $E/evaluate.sh snow 8101 big" \
    "bash $E/search.sh slab 8101 8401; $big bash $E/evaluate.sh slab 8101 big"
