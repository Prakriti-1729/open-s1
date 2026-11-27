# Day 3: the Day 2 recipe on the Gemma 4 12B encoder (2026-11-27)

Question: Day 2 found a recipe that beats CLM on CLM's own Qwen3-8B encoder. Does the same recipe make the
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
| Gemma Stage 1, Day 1 lineage | 60 | | | |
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
