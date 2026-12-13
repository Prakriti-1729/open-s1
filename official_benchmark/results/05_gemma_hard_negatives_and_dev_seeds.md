# Experiment 5: hard negatives on the other Gemma seeds, and 20 T-Rex dev seeds (2026-12-06/08)

## Part 1: hard negatives on Gemma 3M seeds 1 and 2

Question: hard negatives took Gemma seed 0 from 44 to 39 T-Rex deaths per 5 games (Experiment 3). Do they do the same for
the other two 3M seeds?

Setup, identical to `stage2g_hn_s0` (see its `history.json`), in `scripts/run_hardneg_gemma_s12.sh`:
- `train_stage1.py --format gemma --data stage1_cache stage1_cache_extra_2m --max-pairs 3000000`, init from
  `stage1_gemma_3m_s{1,2}/best_replay.pt`, schedule `6:3e-5`, batch 8192, `--hardneg stage2_cache_aligned` (3 Gemini
  negatives per pair, first 1M pairs), weight 2, `--seed` = run seed. Out: `stage2g_hn_s{1,2}`. About 5 min each.
- Every epoch played on validation seeds 100-104 (`results/sweep_gemma_hn_s12.json`), then scored on the dev scorecard.
  The top three s2 epochs were also played on seeds 105-119 (`results/sweep_dev_seeds_more.json`).

### Results (dev split; T-Rex deaths per 5 games, number of seeds in brackets)

| Seed | Before HN (`best_replay.pt`) | After HN, epochs 1-6 | Composite before | Composite after |
|---|---|---|---|---|
| s0 (Experiment 3) | 44.0 (20) | 39.0-41.0 (20) | 0.74 | 0.73-0.75 |
| s1 | 52 (5) | 51-54 (5) | 0.60 | 0.57-0.60 |
| s2 | 48.8 (20) | 48.2-49.0 (20) | 0.71 | 0.71-0.72 |

Reference on the same 20 seeds: CLM 22.8, random policy 56.2 (mean of 58/55/56/56).

- **Hard negatives helped T-Rex on one seed of three.** s1 and s2 are unchanged within a death or two.
- **s1 lost ground off-game.** Banking77 8.2 → 7.5-7.9, Q&A unchanged at about 67 (the other seeds are at about 70),
  and its training validation loss rose (1.055 at epoch 6 vs 0.986 for s2).
- **s2 looked better on 5 seeds than it is.** On seeds 100-104 its epochs scored 47 deaths and composite 0.73-0.74,
  ranking 8th-15th. On 20 seeds they fall to 48-49 deaths and 0.71-0.72, level with s2 before hard negatives. Four s2
  epochs (`best_replay`, 3, 4, 5) still have only the 5-seed block; they differ little from the three replayed.
- So hard negatives are not the way to close Gemma's T-Rex gap. They sharpen a run that already reads labels somewhat
  (s0), which matches Experiment 2 on Qwen.

## Part 2: 15 more T-Rex dev seeds for the shortlist

`logs/dev_seeds_more.sh` played the dev shortlist (16 systems, CLM included) and the random policy on seeds 105-119,
three 5-seed blocks. `scorecard.py` scores each block against CLM and the random policy on the same seeds and averages
the blocks a checkpoint has.

| System | 100-104 | 105-109 | 110-114 | 115-119 | Mean per 5 |
|---|---|---|---|---|---|
| CLM | 23 | 25 | 18 | 25 | 22.8 |
| Qwen control `stage1_qwen_3m_s2/epoch040.pt` | 22 | 19 | 13 | 15 | 17.2 |
| `stage2g_hn_s0/epoch001.pt` | 39 | 41 | 36 | 40 | 39.0 |
| `stage1_gemma_3m_s0/best_replay.pt` | 43 | 43 | 44 | 46 | 44.0 |
| `stage1_gemma_3m_s2/best_replay.pt` | 47 | 47 | 50 | 51 | 48.8 |
| Random policy | 58 | 55 | 56 | 56 | 56.2 |

- The ranking on seeds 100-104 holds on the new blocks. The best Gemma dies about 1.7 times as often as CLM.
- **Dev pick, updated:** `stage2g_hn_s0/epoch001.pt`, composite 0.751. Epochs 2, 4 and 6 of the same run are within
  0.005 of it, and `stage1_gemma_3m_s0/best_replay.pt` (the pick on 5 seeds) is at 0.745. These are a tie. The test
  split already reports `stage2g_hn_s0/epoch006.pt` (0.73) and `stage1_gemma_3m_s0/best_replay.pt` (0.72), so the
  test-side picture doesn't change.
- Checkpoints with fewer T-Rex seeds can rank higher by luck. Compare composites only at equal seed counts (the
  "T-Rex deaths" column in `zeroshot/SCORECARD_dev.md` gives the count).

## Housekeeping

- The first `dev_seeds_more.sh` run stopped on 2026-12-06 at 22:40 partway through seed block 110. Block 110 results
  for 12 systems were in per-checkpoint files but not in `sweep_dev_seeds_more.json`; they were merged in from those
  files. The 3 unfinished Qwen runs and block 115 were rerun (`logs/dev_seeds_more_resume.sh`), and the one other
  unfinished run (`stage1_gemma_3m_s0/epoch030.pt`, block 110) separately (`logs/dev_seeds_more_fill.log`).
- `zeroshot/scorer.py` now also loads `train_stage3.py` checkpoints (separate head state dicts). Dev zero-shot rows for
  the stage 1/2/3 pipeline checkpoints (`stage*_head_training*/best.pt`, `stage3_recovery_final.pt`) are in
  `zeroshot/results/scorecard/dev/` but not ranked, since they have no T-Rex run. Their numbers are unreviewed: one
  (`stage1_head_training_3m_lr3e5/best.pt`, dev Q&A 84.7 vs CLM 71.3) is far above every other system and may
  overlap the old Q&A pool.
