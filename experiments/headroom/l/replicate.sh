#!/bin/bash
# Two checks on the final eval seeds. First, the hand-set latent offsets that looked best in the sweep (picked on eval
# seed 8101, so a pick of the best of 35), with the unchanged controller beside them. Second, the zero-learning-rate
# run on snow: its export has to score like the start controller. Resumable; needs sweep.sh to have exported.
set -uo pipefail
out=logs/headroom_l/sweep
status=0
check() {  # ground, conditions, methods...
    local ground=$1 conditions=$2; shift; shift
    local manifest=$out/replicate_$ground.yaml
    : > $manifest
    for method in sweep_none "$@"; do
        printf -- '- {method: %s, train_seed: 42, robot: AnymalD, checkpoint: %s}\n' "$method" "$out/$method.pt" >> $manifest
    done
    for seed in 8201 8202; do
        for condition in $conditions; do
            uv run --frozen experiments/benchmark/run.py $manifest --only "$condition" --seed $seed \
                --out ${OUT:-logs/headroom_l/benchmark-final} || status=1
        done
    done
}
check ice "paths_ice arena_ice" sweep_z4_-0.5 sweep_z4_-1.0 sweep_z5_-1.0
check slab "friction_0.8" sweep_z7_1.0 sweep_gain_1.5
check snow "paths_snow" sweep_z1_-0.5
for seed in 8201 8202; do
    CONDITIONS=paths_snow POLICY_ARGS="--iterations 499" bash experiments/headroom/l/evaluate.sh snow $seed lr0 || status=1
done
exit $status
