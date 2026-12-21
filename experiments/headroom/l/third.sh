#!/bin/bash
# Third job, three streams on one GPU, each resumable:
#   big:   the ceiling of each arm, 1024 robots x 300 iterations (7.4M steps, 38 times the 500-iteration budget)
#   seeds: two more learner seeds of the latent arms and the full actor on snow and ice, then the evals still missing
#   sweep: hand-set latent offsets on the snow and ice paths
set -uo pipefail
E=experiments/headroom/l
big="TAG=big ENVS=1024 ITERATIONS=300 EVALUATE=0"
seeds=""
for seed in 8402 8403; do
    for ground in snow ice; do
        seeds+="EVALUATE=0 bash $E/v2.sh $ground $seed 8101 latent_offset latent_affine full_actor; "
    done
done
for ground in snow ice slab; do seeds+="bash $E/evaluate.sh $ground 8101 v2; "; done
bash $E/parallel.sh \
    "$big bash $E/v2.sh snow; $big bash $E/v2.sh ice; $big bash $E/v2.sh slab" \
    "$seeds" \
    "bash $E/sweep.sh 8101 paths_ice paths_snow"
