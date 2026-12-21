#!/bin/bash
# Update the Euler checkout, only while no job is queued or running from it: a pull under a running job changed its
# code and gave "Stale file handle" errors. Run on the login node, in the checkout.
set -euo pipefail
if squeue -u "$USER" -h -o %Z | grep -qFx "$PWD"; then
    echo "jobs run from this checkout, not syncing:"; squeue -u "$USER" -o "%i %j %T %Z"; exit 1
fi
GIT_CONFIG_GLOBAL=/dev/null git pull --ff-only
