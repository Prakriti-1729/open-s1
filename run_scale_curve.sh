#!/bin/bash
# Day 2 scale curve on CLM's published Qwen3-8B embeddings: 6M and 10M pairs, fresh heads,
# about the same number of training samples as the 3M run (48 epochs x 3M = 144M):
#   3M : 5:1e-3, 3:1e-4, 40:3e-5   (stage1_qwen_3m, Day 1)
#   6M : 3:1e-3, 2:1e-4, 19:3e-5   (24 epochs)
#   10M: 2:1e-3, 1:1e-4, 12:3e-5   (15 epochs)
# Every epoch is scored on the replay probe; best_replay.pt is kept next to best.pt (val loss).
cd /home/praks/work/system-one
PY=/home/praks/work/envs/si-env/bin/python
wait_for() { until grep -q '^DONE' "$1" 2>/dev/null; do sleep 30; done; }

wait_for logs/qwen_download_10m.log
$PY train_stage1.py --format qwen --data qwen_pretrain_cache/shard_00 --max-pairs 6000000 \
  --schedule 3:1e-3,2:1e-4,19:3e-5 --probe probe_cache_qwen.pt --replay replay_cache_qwen.pt \
  --device cuda:0 --out stage1_qwen_6m > logs/stage1_qwen_6m.log 2>&1
echo "6M exit $?"

wait_for logs/qwen_download_s01.log
$PY train_stage1.py --format qwen --data qwen_pretrain_cache/shard_00 qwen_pretrain_cache/shard_01 \
  --max-pairs 10000000 --schedule 2:1e-3,1:1e-4,12:3e-5 --probe probe_cache_qwen.pt \
  --replay replay_cache_qwen.pt --device cuda:0 --out stage1_qwen_10m > logs/stage1_qwen_10m.log 2>&1
echo "10M exit $?"
