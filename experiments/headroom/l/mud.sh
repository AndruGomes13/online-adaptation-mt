#!/bin/bash
# Mud, which K's table names as the ground with the largest real gap: the frozen control, every arm (second recipe),
# the latent search, the ceiling runs, and their evals on the final eval seed 8201. Three streams, resumable.
set -uo pipefail
E=experiments/headroom/l
alg=agent.algorithm
trained='until [ $(ls logs/rsl_rl/headroom_l_mud/*_s8401_v2/model_499.pt 2>/dev/null | wc -l) -ge 5 ]; do sleep 60; done'
big='TAG=big ENVS=1024 ITERATIONS=300'
bash $E/parallel.sh \
    "TAG=ctrl02 bash $E/train.sh mud frozen 8401 $alg.exploration_std=0.2; EVALUATE=0 bash $E/v2.sh mud 8401; CONDITIONS='paths_mud arena_mud' bash $E/evaluate.sh mud 8201 v2" \
    "bash $E/search.sh mud 8201 8401; $trained; sleep 120; CONDITIONS='tracking_mud tiles_physx' bash $E/evaluate.sh mud 8201 v2" \
    "$big EVALUATE=0 bash $E/v2.sh mud; POLICY_ARGS='--iterations 50 150 299 --robots 1024' bash $E/evaluate.sh mud 8201 big"
