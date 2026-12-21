#!/bin/bash
# usage: run.sh <name> <script and args...>; logs to out/<name>.log
source ~/repos/oamt-env.sh
export NVCC=/usr/local/cuda-12.9/bin/nvcc CUDA_VISIBLE_DEVICES=0
cd ~/repos/oamt-headroom-m/experiments/isaac_lotf
name=$1; shift
../../.venv/bin/python -u "$@" > ../../out/$name.log 2>&1
echo "exit $?" >> ../../out/$name.log
