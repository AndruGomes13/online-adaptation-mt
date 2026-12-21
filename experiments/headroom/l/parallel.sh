#!/bin/bash
# Run each argument as a command, all at once on the job's GPU, and fail if any fails.
#   bash experiments/headroom/l/parallel.sh "bash .../screen.sh slab" "bash .../screen.sh snow"
status=0
pids=()
for command in "$@"; do
    bash -c "$command" &
    pids+=($!)
    sleep 60  # the first process builds the Warp kernels the others then find in the cache
done
for pid in "${pids[@]}"; do wait $pid || status=1; done
exit $status
