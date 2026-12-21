#!/bin/bash
cd ~/repos/oamt-headroom-m
until grep -q "^exit" out/mud_exact.log 2>/dev/null; do sleep 20; done
C=../../ck
./run.sh mud_r3 frozen.py score mud ../../out/mud_r3.json r3_s1=$C/mud_r3_s1/model_3.pt r3_s2=$C/mud_r3_s2/model_3.pt r3_s3=$C/mud_r3_s3/model_3.pt --seeds 42 --seeds 8201 --seeds 8202
for p in rma=$C/rma/exported/model_999.pt priv_ppo=$C/priv_ppo/model_1499.pt start=$C/start/model_1499.pt round3=$C/sand_r3/model_3.pt; do
  ./run.sh sand_${p%%=*} sand.py score ${p#*=} ../../out/sand_${p%%=*}.json --num-envs 6 --batches 8 --seed 100
done
