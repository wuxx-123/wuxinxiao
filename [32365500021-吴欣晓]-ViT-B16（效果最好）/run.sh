#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/pydeps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export HF_HOME="$PWD/hf_cache"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_DISABLE_XET=1
mkdir -p results
nohup /home/ubuntu/experiments/mgfq_v6_env/bin/python -u train.py > results/console.log 2>&1 < /dev/null &
echo $! > results/train.pid
