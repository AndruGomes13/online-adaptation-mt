#!/bin/bash
# Track L's Euler job: installs the environment if it is missing, then runs the given command from the repo root.
#   sbatch [--time=..] [--job-name=..] experiments/headroom/l/job.sbatch bash experiments/headroom/l/sweep.sh 8101
# Every command it is given skips what already finished, so a job that ran out of time is submitted again as it is.
#SBATCH --job-name=hl
#SBATCH --output=logs/euler/%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --gpus=rtx_pro_4500_blackwell:1
set -uo pipefail
source experiments/headroom/l/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
git describe --always --dirty
if [ ! -d .venv ]; then
    SECONDS=0
    git submodule update --init --depth 1 && uv sync --frozen || exit 1
    echo "install: ${SECONDS}s"
fi
mkdir -p logs/headroom_l "$HEADROOM_WORK"
SECONDS=0
"$@"
status=$?
echo "exit $status after ${SECONDS}s: $*"
tar -cf "$HEADROOM_WORK/l-results.tar" --exclude='*.partial.*' logs/headroom_l logs/euler $(ls -d logs/rsl_rl/headroom_l_* 2>/dev/null)
exit $status
