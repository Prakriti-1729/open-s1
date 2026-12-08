#!/bin/bash
# Put the top stage2g_hn_s2 checkpoints on the same 20 T-Rex dev seeds as the shortlist, then rebuild the dev scorecard.
cd /home/praks/work/system-one/official_benchmark
PY=/home/praks/work/envs/si-env/bin/python
for s in 105 110 115; do
  $PY game_sweep.py --name dev_seeds_more --checkpoints ../stage2g_hn_s2/epoch002.pt ../stage2g_hn_s2/epoch001.pt ../stage2g_hn_s2/epoch006.pt --seed $s --seeds 5 --jobs 3 --devices cuda:0 cuda:1
done
cd ../zeroshot && $PY -I scorecard.py dev --swept --device cuda:1 > results/scorecard_dev_rerun2.log 2>&1
echo ALL_DONE
