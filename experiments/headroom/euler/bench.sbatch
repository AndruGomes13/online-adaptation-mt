#!/bin/bash
# Benchmark conditions for a manifest, resumable (run.py skips the results that exist):
#   sbatch [--time=..] experiments/headroom/euler/bench.sbatch <manifest.yaml> <eval seed> '<pattern>' ['<pattern>' ...]
# Results: logs/benchmark/v<VERSION>/ in the repo, and a tar of them in $HEADROOM_WORK.
#SBATCH --job-name=hr-bench
#SBATCH --output=logs/euler/%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --gpus=rtx_pro_4500_blackwell:1
set -uo pipefail
source experiments/headroom/euler/env.sh
manifest=$1 seed=$2; shift 2
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
git describe --always --dirty
status=0
for pattern in "$@"; do
    SECONDS=0
    uv run --frozen experiments/benchmark/run.py "$manifest" --only "$pattern" --seed "$seed" || status=1
    echo "pattern $pattern: ${SECONDS}s"
done
mkdir -p "$HEADROOM_WORK"
tar -cf "$HEADROOM_WORK/benchmark-$(basename "${manifest%.yaml}").tar" logs/benchmark
exit $status
