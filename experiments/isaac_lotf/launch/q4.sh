#!/bin/bash
cd ~/repos/oamt-headroom-m
until grep -q "^exit" out/sand_priv_ppo.log 2>/dev/null; do sleep 30; done
S=../../ck/start/model_1499.pt; R=../../out/loop
for m in contact floor friction nominal; do
  ./run.sh loop_ice_exact_$m adapt.py ice $S $R/ice_exact_$m --model $m --num-envs 256
done
./run.sh loop_mud_exact_contact adapt.py mud $S $R/mud_exact_contact --num-envs 256
./run.sh loop_ice_exact_wrong adapt.py ice $S $R/ice_exact_wrong --num-envs 256 --logs-from $R/mud_exact_contact
