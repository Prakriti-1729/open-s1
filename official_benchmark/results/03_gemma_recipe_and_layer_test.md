# Experiment 3: the Experiment 2 recipe on the Gemma 4 12B encoder (2026-11-27)

Question: Experiment 2 found a recipe that beats CLM on CLM's own Qwen3-8B encoder. Does the same recipe make the
**Gemma 4 12B** System One (the project's own model, on our own 3M encoded pairs) read the labels?

Setup, identical to the Qwen 3M seed runs except for the vectors:
- `train_stage1.py --format gemma`, the same 3M pairs as Gemma Stage 1 (`stage1_cache` + `stage1_cache_extra_2m`).
- Schedule `5:1e-3,3:1e-4,40:3e-5`, batch 8192, fresh heads, seeds 0/1/2 (`stage1_gemma_3m_s{0,1,2}`).
- Replay probe every epoch (`replay_cache_gemma.pt`, the same 2,074 questions as the Qwen cache).
- Selection: per run, top 3 saved epochs by replay score + last epoch + `best_replay.pt`, played on validation seeds 100-104.
- Hard negatives on the best one: 6 epochs at 3e-5, weight 2, our Gemma negatives (`stage2_cache_aligned`: 3 per
  pair, for the first 1M of the 3M pairs; Qwen's had 10 per pair for all 3M) → `stage2g_hn_s0`.

Lockstep 6, shield off, labelled prompt, 60 s per seed, deaths summed over 5 seeds.

## Results

| Model | Validation deaths (100-104) | Test deaths (0-4) | Survived (test) | Agreement (test) |
|---|---|---|---|---|
| CLM-v0.1-8B | 23 | 22 | 0/5 | 88% |
| Gemma Stage 1, Experiment 1 lineage | 60 | | | |
| Gemma 3M seed 0, `best_replay.pt` (epoch 41) | 43 | 46 | 0/5 | 55% |
| Gemma 3M seed 2, best | 47 | | | |
| Gemma 3M seed 1, best | 52 | | | |
| **Gemma seed 0 + hard negatives, epoch 6** | 39 (epochs 1-6: 39-41) | **41** | 0/5 | 57% |
| *Qwen control, same recipe: best seed + hard negatives* | *0* | *0* | *5/5* | *92%* |

All 12 Stage 1 checkpoints played: 43-54 validation deaths (`results/sweep_gemma3m.json`); hard-negative epochs
in `results/sweep_gemma_hn.json`; test seeds in `results/sweep_test_seeds.json`.

## What it means

- The recipe helps Gemma a little: 60 → 43 (Stage 1) → 39-41 (hard negatives). It does not get close to CLM.
- **Seed and checkpoint choice are ruled out.** On Qwen, the same recipe beat CLM in 3 of 5 3M runs. On Gemma,
  0 of 3 runs and 0 of 18 checkpoints come within 15 deaths of it.
- Gemma learns the Q&A task as well as Qwen: validation loss 0.985 vs ~1.00. What it doesn't learn is the
  Safe/Unsafe label reading. Replay probe on trained epochs: Gemma 0.65-0.71 at best, flat through hard negatives;
  Qwen 0.54-0.96 and 1.00 after hard negatives.
- With the head recipe and the data held fixed, **the encoder is the difference.** Gemma 4 12B's last-token,
  last-layer vector supports Q&A retrieval but not reading the labels at this data size; Qwen3-8B's does.
- Caveat: the Gemma hard negatives are a third of Qwen's (3 vs 10 per pair, 1M vs 3M pairs). But on Qwen, hard
  negatives only sharpen a run that already reads labels, and no Gemma run does.

## Next, if continuing on Gemma

The cheapest test of the "last layer" explanation: encode ~200K pairs from a middle layer (and a ¾-depth layer)
of Gemma 4 12B and train the same heads. That needs new encoding, but ~1/15 of the original 3M.

# Experiment 3b: middle-layer Gemma encoding (2026-11-28)

The test above, run. `encode_layers.py` re-encoded the first 200,704 Stage 1 pairs (same texts, order, truncation and
pooling as `stage1_cache`) with Gemma 4 12B, taking the residual stream after decoder layer 24 (½ depth) and 36
(¾ depth) of 48. Check: its last-layer output matches the stored vectors (cosine 0.9996 states, 0.9998 actions).
Identical heads and schedule for every run (`scripts/run_layer_test.sh`: 200K pairs, 144 epochs, 3 seeds); Gemma last
layer and Qwen on the same 200K pairs as controls.

## Validation seeds 100-104, lockstep (deaths; CLM 23)

Best checkpoint per run (by game, of `best_replay` and 2 saved epochs; `results/sweep_layers*.json`):

| 200K pairs | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| **Gemma layer 36** | **0** (5/5; epoch 3 also 0, epoch 5: 3) | **20** | 36 |
| Gemma layer 24 | **0** (5/5) | 60 | 44 |
| Gemma last layer | 59 | 55 | 33 |
| Qwen3-8B (control) | 44 | 28 | 30 |

Control: the layer-36 heads fed last-layer or layer-24 vectors die 65 times, so the heads use what that layer carries.

## Held-out test seeds 0-4

| Model | Lockstep deaths | Survived | Real-time deaths | Survived | Agreement (RT) | Latency p50 / p95 / p99 |
|---|---|---|---|---|---|---|
| CLM-v0.1-8B | 22 | 0/5 | **25** | 0/5 | 87.8% | 16.2 / 26.8 / 49.8 ms |
| **Gemma L36 s0 `best_replay.pt`** | **0** | **5/5** | **8** | 2/5 | **95.6%** | 16.4 / 70.5 / 100 ms |
| Gemma L36 s0 epoch 3 | 0 | 5/5 | | | | |
| Gemma L24 s0 `best_replay.pt` | 0 | 5/5 | | | | |

Real time: run side by side, CLM on GPU 0 and Gemma on GPU 1, no other jobs on either GPU
(`results/realtime/contention_day3.log`); shield off, labelled prompt, 60 s per seed. Files:
`results/realtime/{gemma_L36_s0_best,clm_rerun}.json`, traces in `results/traces/realtime/{gemma_L36,clm_rerun}/`.
CLM's rerun (25) agrees with its Experiment 2 real-time run (20).

**Where the real-time deaths come from.** 24 of CLM's 25 deaths follow an Unsafe pick in the 12 decisions before.
That's true of only 3 of Gemma's 8; the other 5 follow slow decisions (>50 ms) with no Unsafe pick. Gemma 4 12B
encodes long states slower than Qwen3-8B (logged inference time p95 54 ms vs CLM's 0.9 ms), so its tail
latency, not its choices, costs most of its real-time deaths. In lockstep, where latency is removed, it makes no
fatal choice on any test seed.

## What it means

- **The last layer was the bottleneck.** On the same 200K pairs and heads, the ¾-depth layer gives one run that
  never dies and one that ties CLM; the last layer's best is 33. The project's own Gemma 4 12B System One now beats
  CLM on held-out seeds: 0 vs 22 deaths in lockstep, 8 vs 25 in real time, with higher agreement with the planner.
- **Seed variance is large** (L36: 0 / 20 / 36), as it was for Qwen at small data. More L36 pairs and hard
  negatives at L36 are the obvious fixes.
- **Real time is now a latency problem.** Faster Gemma encoding (shorter state prompts, early exit at layer 36
  — the forward already stops there in `encode_layers.py` but not in `benchmark_honest.py` — or bf16 kernels) is the
  cheapest way to cut the remaining deaths.
