#!/bin/bash
# The follow-up manifest on both final eval seeds, resumable: `evals.sh`.
set -uo pipefail
status=0
for seed in 8201 8202; do
    uv run --frozen experiments/benchmark/run.py experiments/headroom/manifests/k-followup.yaml --seed "$seed" || status=1
done
tar -cf "$HEADROOM_WORK/k-followup-results.tar" logs/benchmark
exit $status
