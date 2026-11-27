#!/bin/bash
# Gemma layer test (Day 3b). Same 200,704 pairs (first 98 stage1_cache chunks) for every encoder.
# Schedule = the Qwen 1M runs' (15:1e-3,9:1e-4,120:3e-5, 144 epochs), save every 12, 3 seeds.
#   phase A: gemma last layer (stage1_cache) and the Qwen 200K control (can 200K pairs teach labels at all?)
#   phase B: gemma layers 24 and 36 (stage1_cache_L24/L36, from encode_layers.py)
cd /home/praks/work/system-one
P=/home/praks/work/envs/si-env/bin/python
N=200704
run() {  # name format data probe replay seed device
  $P train_stage1.py --format $2 --data $3 --max-pairs $N --schedule 15:1e-3,9:1e-4,120:3e-5 --batch-size 8192 \
    --save-every 12 --probe $4 --replay $5 --seed $6 --device $7 --out $1 > logs/$1.log 2>&1
}
if [ "$1" = A ]; then
  for s in 0 1 2; do
    run layer_gemma_last_s$s gemma stage1_cache probe_cache_gemma.pt replay_cache_gemma.pt $s cuda:1 &
    run layer_qwen200k_s$s qwen qwen_pretrain_cache/shard_00 probe_cache_qwen.pt replay_cache_qwen.pt $s cuda:0 &
    wait
  done
fi
if [ "$1" = B ]; then
  for s in 0 1 2; do
    run layer_gemma_L24_s$s gemma stage1_cache_L24 probe_cache_gemma_L24.pt replay_cache_gemma_L24.pt $s cuda:0 &
    run layer_gemma_L36_s$s gemma stage1_cache_L36 probe_cache_gemma_L36.pt replay_cache_gemma_L36.pt $s cuda:1 &
    wait
  done
fi
echo PHASE_$1_DONE
