#!/bin/bash
# One more seed of the random-friction RMA, both phases, as the seed-42 run was trained (PhysX, 4096 robots):
# `rma_seed.sh <seed>`. Resumable through train.sh.
set -uo pipefail
seed=$1
train=experiments/headroom/train.sh
$train rma_s${seed}_p1 1499 Oamt-Bench-Rough-RandFriction-Rma-AnymalD --num_envs 4096 --seed "$seed" physics=ovphysx || exit 1
teacher=$(ls -v logs/rsl_rl/anymal_d_bench_rough_rand_friction_rma/*_rma_s${seed}_p1/model_1499.pt | tail -1)
$train rma_s${seed}_p2 999 Oamt-Bench-Rough-RandFriction-Rma-Adapt-AnymalD --num_envs 4096 --seed "$seed" \
    --checkpoint "$teacher" physics=ovphysx || exit 1
student=$(ls -v logs/rsl_rl/anymal_d_bench_rough_rand_friction_rma_adapt/*_rma_s${seed}_p2/model_999.pt | tail -1)
uv run --frozen oamt-eval export "$student"
# where the manifests look for it
ck=logs/ck/rma/s$seed
mkdir -p "$ck" "$HEADROOM_WORK"
cp -r "$(dirname "$student")"/{model_999.pt,exported,params} "$ck/"
tar -cf "$HEADROOM_WORK/rma_s${seed}.tar" --exclude='model_[0-9]*[1-9]50.pt' "$(dirname "$teacher")" "$(dirname "$student")"
