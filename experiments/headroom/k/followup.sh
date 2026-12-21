#!/bin/bash
# The follow-up of 21 Dec, resumable (train.sh and run.py skip what exists): the `longer` control and RMA seed 42 on
# the current stack, then their rows of the table on both final eval seeds.
set -uo pipefail
# the specialists' control: their start on its own task (rough tiles, random friction, PhysX) for their 1500 iterations,
# with their fresh optimizer. The task's critic is privileged since #78; the start's is blind, so the critic stays blind.
experiments/headroom/train.sh longer_n19 2999 Oamt-Bench-Rough-RandFriction-AnymalD --num_envs 4096 --seed 42 \
    --checkpoint logs/ck/rough/start_ppo/model_1499.pt --no-resume_optimizer_state physics=ovphysx \
    'agent.obs_groups.critic=[policy]' || exit 1
run=$(dirname "$(ls -v logs/rsl_rl/*/*_longer_n19/model_2999.pt | tail -1)")
mkdir -p logs/ck/rough/longer_n19 && cp -r "$run"/{model_2999.pt,params} logs/ck/rough/longer_n19/
experiments/headroom/k/rma_seed.sh 42 || exit 1
status=0
for seed in 8201 8202; do
    uv run --frozen experiments/benchmark/run.py experiments/headroom/manifests/k-followup.yaml --seed "$seed" || status=1
done
tar -cf "$HEADROOM_WORK/k-followup.tar" logs/benchmark logs/ck/rma/s42 logs/ck/rough/longer_n19 logs/headroom
exit $status
