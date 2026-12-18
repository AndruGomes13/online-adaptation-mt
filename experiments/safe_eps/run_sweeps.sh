#!/usr/bin/env bash
# Workstream 1 on one GPU: run_sweeps.sh <gpu> <out dir> <physx|newton> label=ckpt[@eps] ...
# EXTRA="--overrides key=value ..." adds sweep.py options (e.g. env.commands.eps.adversarial=True)
set -u
gpu=$1; out=$2; backend=$3; shift 3
mkdir -p "$out"
run() {  # <name> <task> <physics> <replicas> <extra args...>
  local name=$1 task=$2 physics=$3 replicas=$4; shift 4
  echo "$name start $(date)" >> "$out/status"
  CUDA_VISIBLE_DEVICES=$gpu uv run experiments/safe_eps/sweep.py "$task" "$out/$name.csv" "${POLICIES[@]}" \
    --replicas "$replicas" --physics "$physics" "$@" ${EXTRA:-} > "$out/$name.log" 2>&1
  echo "$name exit $? $(date)" >> "$out/status"
}
POLICIES=("$@")
if [ "$backend" = physx ]; then
  run flat Oamt-Eps-Eval-Flat-AnymalD ovphysx 20 --record "$out/flat_states.npz"
  run rough Oamt-Eps-Eval-Rough-AnymalD ovphysx 20 --record "$out/rough_states.npz"
  run soft Oamt-Eps-Eval-Soft-AnymalD ovphysx 20
  run slippery Oamt-Eps-Eval-Slippery-AnymalD ovphysx 20
  run heavy Oamt-Eps-Eval-Heavy-AnymalD ovphysx 20
else
  run newton_flat Oamt-Eps-Eval-Flat-AnymalD newton_mjwarp 20
  run newton_rough Oamt-Eps-Eval-Rough-AnymalD newton_mjwarp 20
  run arena_foam Oamt-Eps-Arena-Foam-AnymalD newton_mjwarp 8
  run arena_ice Oamt-Eps-Arena-Ice-AnymalD newton_mjwarp 8
  run arena_snow Oamt-Eps-Arena-Snow-AnymalD newton_mjwarp 8
fi
