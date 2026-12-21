#!/bin/bash
# The one hand-set change that means the same on every RMA seed: the whole latent scaled by 0.5 or by 0 (what the
# adaptation module says, halved or dropped). On ice (arena, paths) and on rough tiles, eval seeds 8201 and 8202, for
# RMA seeds 42, 43 and 44, beside the unchanged controller. Needs sweep.sh to have exported. Resumable.
set -uo pipefail
status=0
for rma in 42 43 44; do
    root=logs/headroom_l_s$rma; [ $rma = 42 ] && root=logs/headroom_l
    manifest=$root/sweep/gains.yaml
    : > $manifest
    for method in sweep_none sweep_gain_0.5 sweep_gain_0.0; do
        printf -- '- {method: %s, train_seed: %s, robot: AnymalD, checkpoint: %s}\n' $method $rma $root/sweep/$method.pt >> $manifest
    done
    for seed in 8201 8202; do
        for condition in arena_ice paths_ice tiles_physx; do
            uv run --frozen experiments/benchmark/run.py $manifest --only $condition --seed $seed \
                --out $root/benchmark-final >> $root/gains.log 2>&1 || status=1
        done
    done
done
exit $status
