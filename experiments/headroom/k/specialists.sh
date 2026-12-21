#!/bin/bash
# Ground specialists on the current stack, with the recipe of the old ones: the arena training task, 4096 robots,
# warm start from the blind-critic random-friction PPO, 1500 iterations, fresh optimizer. A slab of friction mu is the
# ice arena with that friction. `[SEED=43] specialists.sh snow ice slab_0.8 ...`; resumable through train.sh.
# Seed 42 gives run `spec_<name>`, another seed `spec_<name>_s<seed>`.
set -uo pipefail
start=logs/ck/rough/start_ppo/model_1499.pt
seed=${SEED:-42}
suffix=$([ "$seed" = 42 ] || echo "_s$seed")
status=0
for name in "$@"; do
    case $name in
        slab_*) ground=Ice extra=("env.arena.friction=${name#slab_}") ;;
        *) ground=${name^} extra=() ;;
    esac
    experiments/headroom/train.sh "spec_$name$suffix" 2999 "Oamt-Arena-$ground-AnymalD-Train" --seed "$seed" \
        --checkpoint "$start" --no-resume_optimizer_state "${extra[@]}" || status=1
    run=$(dirname "$(ls -v logs/rsl_rl/anymal_d_arena/*_spec_"$name$suffix"/model_2999.pt 2>/dev/null | tail -1)")
    [ -f "$run/model_2999.pt" ] && mkdir -p "$HEADROOM_WORK" && tar -cf "$HEADROOM_WORK/spec_$name$suffix.tar" "$run/model_2999.pt" "$run/params"
done
exit $status
