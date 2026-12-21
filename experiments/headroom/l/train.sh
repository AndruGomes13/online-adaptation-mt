#!/bin/bash
# One update run on one ground, skipped if it finished: 16 robots, 500 iterations, from the RMA student.
#   bash experiments/headroom/l/train.sh <slab|snow|ice|mud|...> <arm> <learner seed> [overrides...]
# ENVS (16) and ITERATIONS (500) set the budget. The run is logs/rsl_rl/headroom_l_<ground>/<time>_<arm>_s<seed>[_<tag>]; TAG names a variant of the arm.
set -uo pipefail
ground=$1 arm=$2 seed=$3; shift 3
# RMA=43 starts from another RMA seed (logs/ck/rough/random_rma_s43) and keeps everything under headroom_l_s43
root=headroom_l${RMA:+_s$RMA}
start=${START:-logs/ck/rough/random_rma${RMA:+_s$RMA}/model_999.pt}
name=${arm}_s${seed}${TAG:+_$TAG}
logs=logs/rsl_rl/${root}_$ground
last=$((${ITERATIONS:-500} - 1))
if compgen -G "$logs/*_$name/model_$last.pt" > /dev/null; then
    echo "done already: $logs $name"
    exit 0
fi
for partial in "$logs"/*_"$name"; do  # a run that was cut short starts over: it is minutes long
    [ -d "$partial" ] && mv "$partial" "$partial.partial.$(date +%s)"
done
extra=()
case $ground in
    slab) task=Oamt-Arena-Ice-AnymalD-RmaUpdate; extra+=(env.arena.friction=0.8) ;;
    *) task=Oamt-Arena-${ground^}-AnymalD-RmaUpdate ;;
esac
[ "$arm" = full_actor ] && extra+=(agent.algorithm.anchor_weight=0.5)
mkdir -p logs/$root
log=logs/$root/train_${ground}_$name.log
args=(--task $task --num_envs ${ENVS:-16} --seed $seed --max_iterations ${ITERATIONS:-500} --run_name $name --checkpoint $start
    agent.experiment_name=${root}_$ground agent.actor.arm=$arm "${extra[@]}" "$@")
echo "$(date) $(hostname) $(git describe --always --dirty) oamt-train ${args[*]}" >> logs/$root/commands.txt
uv run --frozen oamt-train "${args[@]}" > $log 2>&1 || { echo "FAILED: $ground $name, see $log"; exit 1; }
grep -v "^Module" $log | grep -qi overflow && echo "OVERFLOW in $log"
exit 0
