#!/bin/bash
# Any resumable script under the job environment: `sbatch [--time=..] [--job-name=..] experiments/headroom/euler/run.sbatch <script> [args]`.
#SBATCH --job-name=hr-run
#SBATCH --output=logs/euler/%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --gpus=rtx_pro_4500_blackwell:1
set -uo pipefail
source experiments/headroom/euler/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
git describe --always --dirty
bash "$@"
