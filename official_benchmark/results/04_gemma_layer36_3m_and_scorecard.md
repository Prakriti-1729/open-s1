# Experiment 4: 3M pairs at Gemma layer 36 (2026-12-04), and the scorecard (2026-12-06)

## Part 1: the Experiment 3 recipe on 3M layer-36 pairs

Question: layer 36 reads T-Rex labels at 200K pairs (Experiment 3b), and 3M pairs give general Q&A retrieval (Experiment 3).
Does 3M pairs at layer 36 give both?

Setup, identical to `scripts/run_gemma_seeds.sh` except for the vectors (`scripts/run_l36_3m.sh`):
- Vectors: `stage1_cache_L36` (1M) + `stage1_cache_extra_2m_L36` (2M) from `encode_l36_3m.py`. 22.3 GPU-hours
  in all (`logs/gpu_hours_l36.tsv`).
- `train_stage1.py --format gemma --max-pairs 3000000`, schedule `5:1e-3,3:1e-4,40:3e-5`, batch 8192, fresh heads,
  seeds 0/1/2 (`stage1_gemma_L36_3m_s{0,1,2}`), with replay probe `replay_cache_gemma_L36.pt`.
- Selection: per run, top 3 saved epochs by replay score + last + `best_replay.pt`, played on validation seeds 100-104
  (`results/sweep_gemma_L36_3m.json`).

### Results

| Model | Validation deaths (100-104) | Survived | Agreement |
|---|---|---|---|
| CLM-v0.1-8B | 23 | 1/5 | |
| Layer 36, 200K pairs, `layer_gemma_L36_s0/best_replay.pt` (rerun the same day) | 0 | 5/5 | 93% |
| **Layer 36, 3M pairs: all 12 checkpoints, 3 seeds** | **60-65** | **0/5** | 0-57% |
| Random policy (for scale) | 58 | 0/5 | 47% |

- **All three seeds fail.** Every checkpoint is at random-policy level or worse. The replay probe shows why: by
  epoch 1-2 every seed picks the Unsafe-labelled option on 99-100% of airborne-unsafe states, and it stays at 89-100%.
- **The harness and cache are fine.** The 200K layer-36 model, rerun the same day on the same cache, still gets 0 deaths
  (`results/sweep_control_L36_200k_recheck.json`).
- **Off-game, 3M pairs at layer 36 work.** `stage1_gemma_L36_3m_s1/epoch048.pt`: held-out Q&A recall@1 70.5
  (layer 36 at 200K: 9.3), BFCL 66.0 / 36.2, Banking77 5.1 (`zeroshot/results/gemma_L36_3m_s1_e48.json`).
- **This matches Experiment 2.** On Qwen, label reading came from many passes over few pairs (1M x 144, 3M x 48 epochs) and
  not from more unique data (6M, 10M: 0 of 6 runs). Layer 36 at 200K x 144 epochs reads the labels. Layer 36 at 3M x
  48 doesn't, and no seed got lucky. What the 200K run learns looks like a narrow fit to the label template, picked
  out by game-based checkpoint selection, rather than a capability that grows with data.

## Part 2: the scorecard

Experiment 4 also changes how the project picks models. The goal is a general Gemma 4 12B alternative to CLM, so T-Rex is
now one of four families in `zeroshot/scorecard.py` rather than the target. See `zeroshot/RESULTS.md` ("Scorecard") and
`zeroshot/SCORECARD_{dev,test}.md`.
- Each family is scored as the fraction of CLM's lift over chance. The composite is the mean, each clipped to [0, 1].
- Checkpoints are chosen on the dev split only. The test split reports the picks.
- On test, the best Gemma heads reach **0.72-0.73** of CLM. Layer 36 at 200K scores **0.32**.
