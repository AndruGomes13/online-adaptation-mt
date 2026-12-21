#!/bin/bash
# Final evals of one ground on the eval seeds 8201 and 8202: the last checkpoint of every second-recipe run, of the
# ceiling runs and of the latent searches, with the start controller beside them. Resumable.
#   OUT=logs/headroom_l/benchmark-final bash experiments/headroom/l/final.sh <ground> [learner seeds of the search...]
set -uo pipefail
ground=$1; shift
searches=("$@"); [ ${#searches[@]} -eq 0 ] && searches=(8401)
E=experiments/headroom/l
status=0
for seed in 8201 8202; do
    POLICY_ARGS="--iterations 499" bash $E/evaluate.sh $ground $seed v2 || status=1
    bash $E/search.sh $ground $seed "${searches[@]}" || status=1
    POLICY_ARGS="--iterations 299 --robots 1024" bash $E/evaluate.sh $ground $seed big || status=1
done
exit $status
