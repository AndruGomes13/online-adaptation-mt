#!/bin/bash
cd ~/repos/oamt-headroom-m
C=../../ck; R=../../out/loop
A="--readings shifted --height feet --num-envs 256"
./run.sh loop_mud_start_repro adapt.py mud $C/start/model_1499.pt $R/mud_start_repro $A
./run.sh loop_mud_start_fresh100 adapt.py mud $C/start/model_1499.pt $R/mud_start_fresh100 $A --fresh-critic 100
./run.sh loop_mud_priv_fresh100 adapt.py mud $C/priv_ppo/model_1499.pt $R/mud_priv_fresh100 $A --fresh-critic 100
./run.sh sand_priv_ppo sand.py score $C/priv_ppo/model_1499.pt ../../out/sand_priv_ppo.json --num-envs 6 --batches 4 --seed 100
