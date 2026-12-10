#!/bin/bash
cd /home/praks/work/system-one/official_benchmark
# GPU 0: 2 at a time, then the test seeds of the two best L36 checkpoints
( /home/praks/work/envs/si-env/bin/python game_sweep.py --name layers --jobs 2 --devices cuda:0 --checkpoints ../layer_gemma_L24_s1/best_replay.pt ../layer_gemma_L24_s1/epoch005.pt ../layer_gemma_L24_s2/epoch005.pt ../layer_gemma_L24_s2/epoch001.pt
  /home/praks/work/envs/si-env/bin/python game_sweep.py --name test_seeds --seed 0 --seeds 5 --jobs 2 --devices cuda:0 --checkpoints ../layer_gemma_L36_s0/best_replay.pt ../layer_gemma_L36_s0/epoch003.pt ) > ../logs/finish_gpu0.log 2>&1 &
# GPU 1: wait for the 3 games already running there, then 3 at a time
( while pgrep -f "benchmark_honest.py.*cuda:1" >/dev/null; do sleep 10; done
  /home/praks/work/envs/si-env/bin/python game_sweep.py --name layers --jobs 3 --devices cuda:1 --checkpoints ../layer_gemma_last_s0/epoch001.pt ../layer_gemma_last_s1/best_replay.pt ../layer_gemma_last_s2/best_replay.pt
  /home/praks/work/envs/si-env/bin/python game_sweep.py --name test_seeds --seed 0 --seeds 5 --jobs 1 --devices cuda:1 --checkpoints ../layer_gemma_L24_s0/best_replay.pt ) > ../logs/finish_gpu1.log 2>&1 &
wait
echo ALL_DONE
