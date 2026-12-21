#!/bin/bash
# Check of the ported arena tasks on the current stack: unit tests, then a short run of -Train and of -Adapt.
#SBATCH --job-name=hr-port
#SBATCH --output=logs/euler/%x_%j.out
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --gpus=rtx_pro_4500_blackwell:1
set -uo pipefail
source experiments/headroom/euler/env.sh
git describe --always --dirty
uv run --frozen pytest -q tests/test_arena.py tests/test_rwm.py tests/test_rough_rwm.py tests/test_tasks.py tests/test_cli.py tests/test_arena_sim.py
echo "pytest exit $?"
ground=${1:-Snow}
SECONDS=0
uv run --frozen oamt-train --task Oamt-Arena-$ground-AnymalD-Train --seed 8401 --run_name port_train --max_iterations 20 \
    --checkpoint logs/ck/rough/start_ppo/model_1499.pt --no-resume_optimizer_state > logs/euler/port_train_$ground.txt 2>&1
echo "train exit $? ${SECONDS}s"
SECONDS=0
uv run --frozen oamt-train --task Oamt-Arena-$ground-AnymalD-Adapt --num_envs 16 --seed 8401 --run_name port_adapt --max_iterations 20 \
    --checkpoint logs/ck/priv/s42/model_1499.pt > logs/euler/port_adapt_$ground.txt 2>&1
echo "adapt exit $? ${SECONDS}s"
cat logs/euler/port_*_$ground.txt | grep -v "^Module" | grep -i overflow && echo "OVERFLOW in the logs above"
for f in logs/euler/port_train_$ground.txt logs/euler/port_adapt_$ground.txt; do
    echo "== $f"; grep -E "Learning iteration|Mean reward|Mean episode length|track_lin_vel|terminations|Real/|Traceback|Error" $f | tail -24
done
