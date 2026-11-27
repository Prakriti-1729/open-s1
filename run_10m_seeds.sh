#!/bin/bash
# 10M seeds 1 and 2, one at a time (164 GB of RAM each), after the 6M seed runs free their memory.
cd /home/praks/work/system-one
PY=/home/praks/work/envs/si-env/bin/python
while pgrep -f "out stage1_qwen_6m_s" >/dev/null; do sleep 30; done
for sd in 1 2; do
  $PY train_stage1.py --format qwen --data qwen_pretrain_cache/shard_00 qwen_pretrain_cache/shard_01 \
    --max-pairs 10000000 --schedule 2:1e-3,1:1e-4,12:3e-5 --probe probe_cache_qwen.pt \
    --replay replay_cache_qwen.pt --seed $sd --device cuda:0 --out stage1_qwen_10m_s$sd > logs/stage1_qwen_10m_s$sd.log 2>&1
  echo "10M seed $sd exit $?"
done
