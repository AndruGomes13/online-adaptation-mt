#!/bin/bash
# The second recipe (tag v2) for every arm on one ground, then its benchmark conditions. Resumable.
#   bash experiments/headroom/l/v2.sh <ground> [learner seed] [eval seed] [arms...]
# The ceiling of each arm, 64 times the data per iteration:
#   TAG=big ENVS=1024 ITERATIONS=300 POLICY_ARGS="--iterations 50 150 299 --robots 1024" bash .../v2.sh <ground>
# Against the first recipe: action noise 0.2 in place of the controller's own 0.44, 30 critic-only iterations in
# place of 10, the anchor (0.5) on every arm, and for the arms of a few parameters a fixed learning rate of 1e-3
# (PPO's adaptive rate rises to 1e-2 on them, as their steps barely move the action distribution).
set -uo pipefail
ground=$1 seed=${2:-8401} eval_seed=${3:-8101}; shift; shift || true; shift || true
arms=("$@"); [ ${#arms[@]} -eq 0 ] && arms=(latent_offset latent_affine action_bias adaptation_module full_actor)
here=experiments/headroom/l
alg=agent.algorithm
common="$alg.exploration_std=0.2 $alg.critic_warmup=30 $alg.anchor_weight=0.5"
status=0
for arm in "${arms[@]}"; do
    case $arm in
        latent_offset | latent_affine | action_bias) rate="$alg.schedule=fixed $alg.learning_rate=0.001" ;;
        *) rate="" ;;
    esac
    TAG=${TAG:-v2} bash $here/train.sh $ground $arm $seed $common $rate || status=1
done
[ "${EVALUATE:-1}" = 1 ] && { bash $here/evaluate.sh $ground $eval_seed ${TAG:-v2} || status=1; }
exit $status
