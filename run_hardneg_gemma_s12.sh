#!/bin/bash
# Hard negatives on the other two Gemma 3M seeds, same recipe as stage2g_hn_s0 (see its history.json config):
# init from the seed's best_replay.pt, 6 epochs at 3e-5, stage2_cache_aligned (3 Gemini negatives per pair, first 1M
# pairs), weight 2. Waits for the dev_seeds_more sweep to finish, then plays every epoch on validation seeds 100-104.
cd /home/praks/work/system-one
PY=/home/praks/work/envs/si-env/bin/python
until grep -aq '^ALL_DONE' logs/dev_seeds_more_resume.log; do sleep 60; done
run() {  # seed device
  $PY train_stage1.py --format gemma --data stage1_cache stage1_cache_extra_2m --max-pairs 3000000 \
    --init stage1_gemma_3m_s$1/best_replay.pt --schedule 6:3e-5 --batch-size 8192 \
    --hardneg stage2_cache_aligned --hard-neg-weight 2.0 --probe probe_cache_gemma.pt --replay replay_cache_gemma.pt \
    --seed $1 --device $2 --out stage2g_hn_s$1 > logs/stage2g_hn_s$1.log 2>&1
  echo "stage2g_hn_s$1 exit $?"
}
run 1 cuda:0 &
run 2 cuda:1 &
wait
cd official_benchmark
$PY game_sweep.py --name gemma_hn_s12 \
  --checkpoints ../stage2g_hn_s{1,2}/epoch00{1,2,3,4,5,6}.pt ../stage2g_hn_s{1,2}/best_replay.pt \
  --seed 100 --seeds 5 --jobs 6 --devices cuda:0 cuda:1
echo ALL_DONE
