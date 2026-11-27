#!/bin/bash
# Day 2 mid-training with CLM's published Qwen3-8B hard negatives (10 per pair, weight 2), on the
# 3M pairs they are aligned with, 6 epochs at 3e-5, starting from finished Stage 1 checkpoints:
#   rescue : Day 1 run's last epoch (60 test deaths)
#   improve: 3M rerun's replay-best epoch (2 test deaths)
cd /home/praks/work/system-one
PY=/home/praks/work/envs/si-env/bin/python
until grep -aq '^DONE' logs/qwen_hardneg_download.log; do sleep 30; done
run() {
  $PY train_stage1.py --format qwen --data qwen_pretrain_cache/shard_00 --max-pairs 3000000 --init "$2" \
    --schedule 6:3e-5 --hardneg qwen_hardneg_cache --hard-neg-weight 2.0 --probe probe_cache_qwen.pt \
    --replay replay_cache_qwen.pt --device cuda:1 --out "$1" > "logs/$1.log" 2>&1
  echo "$1 exit $?"
}
run stage2q_hn_rescue stage1_qwen_3m/latest.pt
run stage2q_hn_improve stage1_qwen_3m_replay/best_replay.pt
