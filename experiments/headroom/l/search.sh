#!/bin/bash
# The gradient-free latent search on one ground for the given learner seeds, then its benchmark conditions.
#   bash experiments/headroom/l/search.sh <ground> [eval seed] [learner seeds...]
# MODE=pick picks one of 17 fixed offsets instead; EVAL_SEEDS="8201 8202" evaluates on several seeds.
set -uo pipefail
ground=$1 eval_seed=${2:-8101}; shift; shift || true
seeds=("$@"); [ ${#seeds[@]} -eq 0 ] && seeds=(8401)
status=0
mode=${MODE:-search} command=; [ $mode = pick ] && command=pick
for seed in "${seeds[@]}"; do
    out=logs/headroom_l/$mode/${ground}_s$seed
    uv run --frozen experiments/headroom/l/latent_search.py $command $ground --seed $seed \
        >> logs/headroom_l/${mode}_${ground}_s$seed.log 2>&1 || { status=1; echo "FAILED search: $ground $seed"; continue; }
    for condition in $(uv run --frozen python -c "
import sys; sys.path.insert(0, 'experiments/headroom/l')
from policies import CONDITIONS, FORGOT
print(*CONDITIONS['$ground'], *FORGOT)"); do
        for one in ${EVAL_SEEDS:-$eval_seed}; do
            uv run --frozen experiments/benchmark/run.py $out/policies.yaml --only "$condition" --seed $one \
                --out ${OUT:-logs/headroom_l/benchmark} >> logs/headroom_l/eval_${mode}_${ground}_$one.log 2>&1 || status=1
        done
    done
done
exit $status
