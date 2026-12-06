#!/bin/bash
# Day 4: the Day 3 Gemma 3M recipe on layer-36 vectors (stage1_cache_L36 + stage1_cache_extra_2m_L36, from encode_l36_3m.py).
# Identical to run_gemma_seeds.sh except --data/--probe/--replay. Fresh heads, 3 seeds, then the validation sweep
# (seeds 100-104; per run: top 3 saved epochs by replay + last + best_replay). Test seeds 0-4 are run separately on the pick.
cd /home/praks/work/system-one
P=/home/praks/work/envs/si-env/bin/python
run() {  # seed device
  $P train_stage1.py --format gemma --data stage1_cache_L36 stage1_cache_extra_2m_L36 --max-pairs 3000000 \
    --schedule 5:1e-3,3:1e-4,40:3e-5 --batch-size 8192 \
    --probe probe_cache_gemma_L36.pt --replay replay_cache_gemma_L36.pt \
    --seed $1 --device $2 --out stage1_gemma_L36_3m_s$1 > logs/stage1_gemma_L36_3m_s$1.log 2>&1
}
run 0 cuda:0 &
sleep 240
run 1 cuda:1 &
sleep 240
run 2 cuda:0 &
wait
echo TRAIN_DONE
cd official_benchmark
$P game_sweep.py --name gemma_L36_3m --run-dir ../stage1_gemma_L36_3m_s{0,1,2} --top 3 --jobs 4 --devices cuda:0 cuda:1
echo ALL_DONE
