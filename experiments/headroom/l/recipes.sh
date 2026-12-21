#!/bin/bash
# Second screen: which PPO settings let a latent offset learn at all? One ground, learner seed 8401. Resumable.
#   bash experiments/headroom/l/recipes.sh <ground>
# ctrl / ctrl02: nothing trainable, the start controller under the action noise of each setting (the reference curve).
set -uo pipefail
ground=$1
train=experiments/headroom/l/train.sh
alg=agent.algorithm
fixed="$alg.schedule=fixed $alg.learning_rate=0.001 $alg.critic_warmup=30"
TAG=ctrl bash $train $ground frozen 8401
TAG=ctrl02 bash $train $ground frozen 8401 $alg.exploration_std=0.2
TAG=a bash $train $ground latent_offset 8401 $fixed
TAG=b bash $train $ground latent_offset 8401 $fixed $alg.exploration_std=0.2
TAG=c bash $train $ground latent_offset 8401 $fixed $alg.exploration_std=0.2 $alg.anchor_weight=0.5
TAG=d bash $train $ground latent_offset 8401 $alg.critic_warmup=30 $alg.exploration_std=0.2
# the zero-learning-rate control: every parameter trainable, none may move
TAG=lr0 bash $train $ground full_actor 8401 $alg.schedule=fixed $alg.learning_rate=0.0
