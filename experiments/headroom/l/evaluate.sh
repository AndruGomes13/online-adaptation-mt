#!/bin/bash
# Export the finished update runs of a ground and run the benchmark conditions that are missing for them.
#   bash experiments/headroom/l/evaluate.sh <ground> [eval seed]
set -uo pipefail
ground=$1 seed=${2:-8101}
uv run --frozen experiments/headroom/l/policies.py $ground || exit 1
status=0
for condition in $(uv run --frozen python -c "
import sys; sys.path.insert(0, 'experiments/headroom/l')
from policies import CONDITIONS, FORGOT
print(*CONDITIONS['$ground'], *FORGOT)"); do
    uv run --frozen experiments/benchmark/run.py logs/headroom_l/policies/$ground/policies.yaml \
        --only "$condition" --seed $seed --out logs/headroom_l/benchmark \
        > logs/headroom_l/eval_${ground}_${condition}_$seed.log 2>&1 || { status=1; echo "FAILED evals: $ground $condition"; }
done
exit $status
