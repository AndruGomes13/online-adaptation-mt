#!/usr/bin/env bash
# Workstreams 2-4 on one GPU: run_scenarios.sh <gpu> <cond ckpt> <robust ckpt> <out dir> [run ...]
# runs: ws2 ws2_lane ws3 ws4 ws4_lane ws2_noise30 (all by default)
set -u
gpu=$1; cond=$2; robust=$3; out=$4; shift 4
runs=("$@"); [ ${#runs[@]} -eq 0 ] && runs=(ws2 ws2_lane ws3 ws4 ws4_lane ws2_noise30)
mkdir -p "$out"
for name in "${runs[@]}"; do
  case $name in
    ws2) args=(--set ws2 --extra "robust=$robust@1.0") ;;
    ws2_lane) args=(--set ws2_lane --extra "robust=$robust@1.0") ;;
    ws2_noise30) args=(--set ws2 --force-noise 30) ;;
    *) args=(--set "$name") ;;
  esac
  echo "$name start $(date)" >> "$out/status"
  CUDA_VISIBLE_DEVICES=$gpu uv run experiments/safe_eps/scenarios.py "$cond" "$out/$name" --physics ovphysx "${args[@]}" > "$out/$name.log" 2>&1
  echo "$name exit $? $(date)" >> "$out/status"
done
