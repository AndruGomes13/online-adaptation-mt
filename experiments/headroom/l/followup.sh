#!/bin/bash
# The follow-up on another RMA seed, four streams on one GPU, resumable:
#   RMA=43 bash experiments/headroom/l/followup.sh        (start: logs/ck/rough/random_rma_s43/model_999.pt)
# 1. the hand-set latent sweep on ice (arena and paths, eval seed 8101), the pick by pick_offset.py's rule, and the
#    picked offsets with the unchanged controller on 8201 and 8202 (arena, paths, rough tiles);
# 2. latent offset and the anchored full actor, second recipe, learner seed 8401, on snow, mud and ice, with final
#    evals on 8201 and 8202 beside the start controller (the exporter checks every erased update against it).
# EXTRA="<command>" adds a stream.
set -uo pipefail
: "${RMA:?set RMA to the RMA seed}"
export RMA
E=experiments/headroom/l
root=logs/headroom_l_s$RMA
final=$root/benchmark-final
mkdir -p $root/policies
# the start controller once, before the streams that would each write it
[ -f $root/policies/l_start.pt ] || uv run --frozen experiments/headroom/update_export.py start \
    logs/ck/rough/random_rma_s$RMA/model_999.pt $root/policies/l_start.pt || exit 1
confirm="for seed in 8201 8202; do for condition in arena_ice paths_ice tiles_physx; do uv run --frozen experiments/benchmark/run.py $root/sweep/picked.yaml --only \$condition --seed \$seed --out $final >> $root/confirm.log 2>&1 || exit 1; done; done"
arms() {  # ground: train both arms, then the final evals
    echo "EVALUATE=0 bash $E/v2.sh $1 8401 8101 latent_offset full_actor && for seed in 8201 8202; do OUT=$final POLICY_ARGS='--iterations 499' bash $E/evaluate.sh $1 \$seed v2 || exit 1; done"
}
bash $E/parallel.sh \
    "bash $E/sweep.sh 8101 arena_ice paths_ice > $root/sweep.log 2>&1; uv run --frozen python $E/pick_offset.py $root/benchmark/v3 $root/sweep $RMA > $root/picked.txt && $confirm" \
    "$(arms ice)" "$(arms snow)" "$(arms mud)" ${EXTRA:+"$EXTRA"}
