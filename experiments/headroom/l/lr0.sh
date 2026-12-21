#!/bin/bash
# The zero-learning-rate control (RMA seed 42) on ice and mud: 500 iterations that must leave the controller as it
# was, evaluated beside the start controller on paths and in the arena, seeds 8201 and 8202. Resumable.
set -uo pipefail
E=experiments/headroom/l
status=0
for ground in ice mud; do
    TAG=lr0 bash $E/train.sh $ground full_actor 8401 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.0 || status=1
    for seed in 8201 8202; do
        CONDITIONS="paths_$ground arena_$ground" OUT=logs/headroom_l/benchmark-final POLICY_ARGS="--iterations 499" \
            bash $E/evaluate.sh $ground $seed lr0 || status=1
    done
done
exit $status
