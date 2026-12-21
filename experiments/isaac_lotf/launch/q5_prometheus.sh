#!/bin/bash
cd ~/repos/oamt-headroom-m
K=../../ck/k
for s in 43 44; do ./run.sh check_rma_s$s frozen.py check $K/rma/s$s/exported/model_999.pt; done
P="rma_s43=$K/rma/s43/exported/model_999.pt rma_s44=$K/rma/s44/exported/model_999.pt priv_s42=$K/priv/s42/model_1499.pt priv_s43=$K/priv/s43/model_1499.pt priv_s44=$K/priv/s44/model_1499.pt"
S="--seeds 42 --seeds 8201 --seeds 8202"
./run.sh seeds_ice frozen.py score ice ../../out/seeds_ice.json $P $S
./run.sh seeds_ice_exact frozen.py score ice ../../out/seeds_ice_exact.json $P --readings exact $S
./run.sh seeds_mud frozen.py score mud ../../out/seeds_mud.json $P $S
./run.sh seeds_mud_exact frozen.py score mud ../../out/seeds_mud_exact.json $P --readings exact $S
