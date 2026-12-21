#!/bin/bash
# Export the finished update runs of a ground and run the benchmark conditions that are missing for them.
#   bash experiments/headroom/l/evaluate.sh <ground> [eval seed] [tags...]     (CONDITIONS="paths_snow" narrows them;
#   POLICY_ARGS="--iterations 299 --robots 1024" for runs of another budget)
set -uo pipefail
ground=$1 seed=${2:-8101}; shift; shift || true
name=policies tags=()
if [ $# -gt 0 ]; then name=$(IFS=-; echo "$*"); for tag in "$@"; do tags+=(--tags "$tag"); done; fi
uv run --frozen experiments/headroom/l/policies.py $ground --manifest $name "${tags[@]}" ${POLICY_ARGS:-} || exit 1
status=0
root=logs/headroom_l${RMA:+_s$RMA}
for condition in ${CONDITIONS:-$(uv run --frozen python -c "
import sys; sys.path.insert(0, 'experiments/headroom/l')
from policies import CONDITIONS, FORGOT
print(*CONDITIONS['$ground'], *FORGOT)")}; do
    uv run --frozen experiments/benchmark/run.py $root/policies/$ground/$name.yaml \
        --only "$condition" --seed $seed --out ${OUT:-$root/benchmark} \
        >> $root/eval_${ground}_${condition}_$seed.log 2>&1 || { status=1; echo "FAILED evals: $ground $condition"; }
done
exit $status
