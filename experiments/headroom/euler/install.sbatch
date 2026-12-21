#!/bin/bash
# Install the environment inside a job: `sbatch experiments/headroom/euler/install.sbatch` from the repo root.
#SBATCH --job-name=hr-install
#SBATCH --output=logs/euler/%x_%j.out
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --gpus=rtx_pro_4500_blackwell:1
set -euo pipefail
source experiments/headroom/euler/env.sh
nvidia-smi
SECONDS=0
git submodule update --init --depth 1
uv sync --frozen
echo "install: ${SECONDS}s"
du -sh .venv; find .venv | wc -l
uv run --frozen python -c "import torch, warp; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run --frozen python -c "import isaaclab, newton; print('isaaclab', isaaclab.__file__, 'newton', newton.__version__)"
