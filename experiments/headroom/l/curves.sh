#!/bin/bash
# The training curves of update runs: mean episode return (last 100 episodes) and the update's size, by iteration.
#   bash experiments/headroom/l/curves.sh logs/headroom_l/train_snow_*.log
for log in "$@"; do
    printf '%-52s' "$(basename $log .log)"
    for at in 30 50 100 150 250 350 500; do
        printf ' %7s/%-5s' "$(grep 'Mean reward' $log | sed -n ${at}p | awk '{print $NF}')" \
            "$(grep 'Distance from start' $log | sed -n ${at}p | awk '{print $NF}')"
    done
    echo
done
