#!/bin/bash
# Resume of dev_seeds_more.sh (interrupted 2026-12-06 22:40 during seed 110): the 3 unfinished Qwen checkpoints on
# seed 110, then everything on seed 115. game_sweep merges into results/sweep_dev_seeds_more.json.
cd /home/praks/work/system-one/official_benchmark
PY=/home/praks/work/envs/si-env/bin/python
$PY game_sweep.py --name dev_seeds_more --checkpoints ../stage1_qwen_3m_s2/epoch040.pt ../stage1_qwen_3m_s2/epoch030.pt ../stage1_qwen_3m_s2/best_replay.pt --seed 110 --seeds 5 --jobs 3 --devices cuda:0 cuda:1
s=115
$PY benchmark_honest.py --policy random --no-guard --lockstep 6 --seed $s --seeds 5 --out results/sweeps/baselines/random_seed${s}x5.json > results/sweeps/baselines/random_seed${s}x5.log 2>&1 &
$PY game_sweep.py --name dev_seeds_more --checkpoints clm ../stage1_gemma_3m_s0/best_replay.pt ../stage2g_hn_s0/epoch001.pt ../stage2g_hn_s0/epoch004.pt ../stage2g_hn_s0/epoch006.pt ../stage2g_hn_s0/epoch002.pt ../stage2g_hn_s0/epoch003.pt ../stage1_gemma_3m_s2/epoch048.pt ../stage1_gemma_3m_s2/best_replay.pt ../stage2g_hn_s0/epoch005.pt ../stage1_gemma_3m_s2/epoch040.pt ../stage1_gemma_3m_s0/epoch048.pt ../stage1_gemma_3m_s0/epoch030.pt ../stage1_qwen_3m_s2/epoch040.pt ../stage1_qwen_3m_s2/epoch030.pt ../stage1_qwen_3m_s2/best_replay.pt --seed $s --seeds 5 --jobs 6 --devices cuda:0 cuda:1
wait
echo ALL_DONE
