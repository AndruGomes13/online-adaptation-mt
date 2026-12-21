#!/bin/bash
cd ~/repos/oamt-headroom-m
C=../../ck
for p in rma=$C/rma/exported/model_999.pt priv_ppo=$C/priv_ppo/model_1499.pt; do
  ./run.sh sand_${p%%=*} sand.py score ${p#*=} ../../out/sand_${p%%=*}.json --num-envs 6 --batches 8 --seed 100
done
