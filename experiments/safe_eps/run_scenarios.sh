#!/usr/bin/env bash
# Workstreams 2-4 on one GPU: run_scenarios.sh <gpu> <cond ckpt> <robust ckpt> <out dir>
set -u
gpu=$1; cond=$2; robust=$3; out=$4
mkdir -p "$out"
run() {  # <name> <args...>
  local name=$1; shift
  echo "$name start $(date)" >> "$out/status"
  CUDA_VISIBLE_DEVICES=$gpu uv run experiments/safe_eps/scenarios.py "$cond" "$out/$name" --physics ovphysx "$@" > "$out/$name.log" 2>&1
  echo "$name exit $? $(date)" >> "$out/status"
}
run ws2 --set ws2 --extra "robust=$robust@1.0"
run ws2_lane --set ws2_lane --extra "robust=$robust@1.0"
run ws3 --set ws3
run ws4 --set ws4
run ws4_lane --set ws4_lane
run ws2_noise30 --set ws2 --force-noise 30
