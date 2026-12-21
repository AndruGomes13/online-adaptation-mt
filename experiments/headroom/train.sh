#!/bin/bash
# A training run that a later call continues: `train.sh <run name> <last iteration> <task> [oamt-train args]`.
# The first call starts with the given args (a warm start's `--checkpoint`, its `--no-resume_optimizer_state`); a later
# one finds the run's newest checkpoint, restores it with its optimizer and trains the iterations left. rsl_rl saves a
# run that starts at iteration s and trains n as model_<s+n-1>: a fresh 1500 ends at 1499, a warm start from 1499 at 2998.
set -uo pipefail
name=$1 last=$2 task=$3; shift 3
mkdir -p logs/headroom
latest=$(ls -v logs/rsl_rl/*/*_"$name"/model_*.pt 2>/dev/null | tail -1)
args=("$@")
if [ -n "$latest" ]; then
    at=${latest##*model_}; at=${at%.pt}
    if [ "$at" -ge "$last" ]; then echo "$name: done ($latest)"; exit 0; fi
    args=()
    while [ $# -gt 0 ]; do
        case $1 in
            --checkpoint | --max_iterations) shift 2 ;;
            --no-resume_optimizer_state) shift ;;
            *) args+=("$1"); shift ;;
        esac
    done
    args+=(--checkpoint "$latest" --max_iterations $((last - at + 1)))
    echo "$name: continuing from $latest"
fi
echo "$(date) $(hostname) $(git describe --always --dirty) oamt-train --task $task --run_name $name ${args[*]}" >> "logs/headroom/$name.cmd"
uv run --frozen oamt-train --task "$task" --run_name "$name" "${args[@]}" >> "logs/headroom/$name.txt" 2>&1
status=$?
grep -v "^Module" "logs/headroom/$name.txt" | grep -qi overflow && echo "$name: OVERFLOW in logs/headroom/$name.txt"
echo "$name: exit $status"
exit $status
