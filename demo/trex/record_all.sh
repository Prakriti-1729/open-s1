#!/bin/bash
# Record the three demo systems on test seeds 0-4 (lockstep 6, shield off), one process each.
cd /home/praks/work/system-one
PY=/home/praks/work/envs/si-env/bin/python
$PY -I demo/trex/record.py --system clm --label "CLM-v0.1-8B (Qwen3-8B)" --device cuda:0 --out demo/trex/data/clm.json > logs/demo_record_clm.log 2>&1 &
$PY -I demo/trex/record.py --system layer_gemma_L36_s0/best_replay.pt --label "Gemma 4 12B, layer 36 (T-Rex specialist)" --device cuda:1 --out demo/trex/data/gemma_L36.json > logs/demo_record_gemma_L36.log 2>&1 &
$PY -I demo/trex/record.py --system stage2g_hn_s0/epoch006.pt --label "Gemma 4 12B, general (best scorecard)" --device cuda:0 --out demo/trex/data/gemma_general.json > logs/demo_record_gemma_general.log 2>&1 &
wait
echo ALL_DONE
