#!/bin/bash
cd ~/repos/oamt-headroom-m
until grep -q "^exit" out/sand_rma.log 2>/dev/null; do sleep 30; done
C=../../ck; R=../../out/loop
A="--readings shifted --height feet --num-envs 256 --fresh-critic 30"
./run.sh loop_mud_priv adapt.py mud $C/priv_ppo/model_1499.pt $R/mud_priv $A
./run.sh loop_mud_start_fresh adapt.py mud $C/start/model_1499.pt $R/mud_start_fresh $A
./run.sh loop_ice_priv adapt.py ice $C/priv_ppo/model_1499.pt $R/ice_priv $A
./run.sh sand_priv_ppo sand.py score $C/priv_ppo/model_1499.pt ../../out/sand_priv_ppo.json --num-envs 6 --batches 4 --seed 100
