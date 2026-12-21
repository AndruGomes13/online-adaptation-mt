#!/bin/bash
# Can a latent offset change behaviour at all? Hand-set offsets along each latent axis, on the dry slab.
#   bash experiments/headroom/l/sweep.sh [eval seed] [conditions...]     (from the repo root, resumable)
set -uo pipefail
seed=${1:-8101}; shift || true
conditions=("${@:-friction_0.8}")
root=logs/headroom_l${RMA:+_s$RMA}
start=logs/ck/rough/random_rma${RMA:+_s$RMA}/model_999.pt
out=$root/sweep
manifest=$out/policies.yaml
mkdir -p $out
: > $manifest
entry() {  # method, file
    printf -- '- {method: %s, train_seed: %s, robot: AnymalD, checkpoint: %s}\n' "$1" "${RMA:-42}" "$2" >> $manifest
}
export_start() {  # method, args...
    local method=$1; shift
    [ -f $out/$method.pt ] || uv run --frozen experiments/headroom/update_export.py start $start $out/$method.pt "$@"
    entry $method $out/$method.pt
}
export_start sweep_none
for axis in 0 1 2 3 4 5 6 7; do
    for value in -1.0 -0.5 0.5 1.0; do
        offset=$(python3 -c "print(','.join('$value' if i == $axis else '0' for i in range(8)))")
        export_start "sweep_z${axis}_${value}" "--latent-offset=$offset"
    done
done
for scale in 0.0 0.5 1.5; do  # the whole latent scaled: 0 removes what the adaptation module says
    gain=$(python3 -c "print(','.join(['$scale'] * 8))")
    export_start "sweep_gain_${scale}" "--latent-gain=$gain"
done
status=0
for condition in "${conditions[@]}"; do
    uv run --frozen experiments/benchmark/run.py $manifest --only "$condition" --seed $seed --out ${OUT:-$root/benchmark} || status=1
done
exit $status
