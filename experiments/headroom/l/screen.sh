#!/bin/bash
# One ground: every arm from one learner seed, then the benchmark conditions of that ground. Resumable.
#   bash experiments/headroom/l/screen.sh <ground> [learner seed] [eval seed] [arms...]
set -uo pipefail
ground=$1 seed=${2:-8401} eval_seed=${3:-8101}; shift; shift || true; shift || true
arms=("$@"); [ ${#arms[@]} -eq 0 ] && arms=(latent_offset latent_affine action_bias adaptation_module full_actor)
here=experiments/headroom/l
status=0
for arm in "${arms[@]}"; do
    bash $here/train.sh $ground $arm $seed || status=1
done
bash $here/evaluate.sh $ground $eval_seed || status=1
exit $status
