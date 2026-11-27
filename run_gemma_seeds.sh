#!/bin/bash
# Day 3: the Day 2 Qwen recipe applied to the Gemma 4 12B vectors (same 3M pairs as Gemma Stage 1).
# Identical to stage1_qwen_3m_s{0,1,2} except --format/--data/--probe/--replay. Fresh heads, 3 seeds.
# Staggered starts: each run holds ~46 GB of vectors in RAM and peaks ~92 GB while loading.
cd /home/praks/work/system-one
P=/home/praks/work/envs/si-env/bin/python
run() {  # seed device
  $P train_stage1.py --format gemma --data stage1_cache stage1_cache_extra_2m --max-pairs 3000000 \
    --schedule 5:1e-3,3:1e-4,40:3e-5 --batch-size 8192 \
    --probe probe_cache_gemma.pt --replay replay_cache_gemma.pt \
    --seed $1 --device $2 --out stage1_gemma_3m_s$1 > logs/stage1_gemma_3m_s$1.log 2>&1
}
run 0 cuda:0 &
sleep 240
run 1 cuda:1 &
sleep 240
run 2 cuda:0 &
wait
echo ALL_DONE
