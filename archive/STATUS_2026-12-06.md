# System One: status report (2026-12-06)

Replaces the claims in `COMPLETE_REPORT.md` and `CORRECTED_REPORT.md`, which are kept unchanged for history.
Every number below comes from a file in this repo, cited inline.

> **Where the project stands (2026-12-06).** The goal is a general Gemma 4 12B alternative to CLM, judged by the
> scorecard (`zeroshot/scorecard.py`, `zeroshot/RESULTS.md`). Four families (T-Rex, Banking77, BFCL, held-out Q&A),
> each scored as the fraction of CLM's lift over chance. Checkpoints are chosen on a dev split and reported on a
> separate test split. **On test, the best Gemma heads reach 0.72-0.73 of CLM** (`stage2g_hn_s0/epoch006.pt`,
> `stage1_gemma_3m_s0/best_replay.pt`; 3M pairs, last layer). They match CLM on held-out Q&A (69-70 vs 68.0
> recall@1 on a fresh pool) and trail on T-Rex (41-46 vs 22 deaths), Banking77 (9-10 vs 13.5) and BFCL (71 vs 80).
> The layer-36 model behind the Day 3b T-Rex result scores 0.32: it beats CLM at T-Rex and is near chance on the rest.
>
> **Day 4 (`official_benchmark/results/DAY4_RESULTS.md`).** 3M pairs at layer 36 (22.3 GPU-hours of encoding) fail
> at T-Rex in all 3 seeds (60-65 validation deaths, random policy 58) but recover Q&A retrieval (70.5). So T-Rex
> label reading comes from many passes over few pairs, as Day 2 found on Qwen, not from more data.
>
> **Day 5 (`official_benchmark/results/DAY5_RESULTS.md`).** Hard negatives on the other two Gemma 3M seeds don't move
> T-Rex (s1 52 → 51-54, s2 48.8 → 48.2-49.0 deaths per 5 games; s0 had gone 44 → 39), and s1 loses some Banking77. So
> hard negatives won't close Gemma's T-Rex gap. With 20 T-Rex dev seeds for the shortlist the ranking holds (CLM 22.8,
> best Gemma `stage2g_hn_s0/epoch001.pt` 39.0); the top Gemma checkpoints tie at 0.745-0.751 on dev.

> **Zero-shot suite (2026-11-28, `zeroshot/RESULTS.md`).** No training on any benchmark. The T-Rex winner (Gemma L36)
> is a specialist: near chance on Banking77/BFCL. Gemma 3M + HN (last layer) ties CLM on held-out Q&A retrieval
> (70.8 vs 71.3 recall@1) and beats our Qwen control everywhere off-game; CLM leads on BFCL (94 vs 88, 69 vs 53) and
> Banking77 (13.5 vs 9.1). No model is a zero-shot SWE verifier (all within ±3 of random best-of-3).
>
> **Day 3b (2026-11-28, `official_benchmark/results/DAY3_RESULTS.md`): Gemma layer 36 beats CLM at T-Rex (only; see the scorecard above).**
> Same heads, 200K pairs, but the state/action vector is taken from Gemma's layer 36 of 48 instead of the last
> layer. On held-out test seeds: **0 deaths, 5/5 survived in lockstep** (CLM 22, 0/5); **8 deaths in real time vs
> CLM's 25**, run side by side on one uncontended GPU each, with 95.6% vs 87.8% agreement with the planner. Most of
> Gemma's real-time deaths follow slow decisions, not wrong ones. Seed variance is large (layer 36: 0 / 20 / 36
> validation deaths); the last layer's best on the same data is 33.
>
> **Day 3 (`official_benchmark/results/DAY3_RESULTS.md`), the project's own Gemma 4 12B model.** The Day 2 recipe on our
> 3M Gemma pairs: 3 fresh seeds, game-selected checkpoints, then hard negatives. Best Gemma model: **41 test deaths**
> (CLM 22, Gemma Day 1 60). 0 of 18 Gemma checkpoints come within 15 deaths of CLM, while the same recipe on Qwen beats
> it. With recipe and data fixed, the encoder is the difference: Gemma's last-layer vector learns Q&A retrieval
> (val loss 0.985 vs Qwen ~1.00) but not Safe/Unsafe label reading.
>
> **Day 2 (Qwen control, `official_benchmark/results/DAY2_RESULTS.md`).** The setup:
> - Heads trained by `train_stage1.py` on CLM's published Qwen3-8B embeddings, so they sit on CLM's own encoder.
> - 3M Q&A pairs, then 6 epochs on the published hard negatives for those pairs.
>
> In lockstep T-Rex on held-out seeds it gets **0 deaths, 5/5 survived**, versus CLM-v0.1-8B's 22 deaths, 0/5.
> In real time (same seeds, one GPU each): **1 death, 4/5**, versus CLM's 20 deaths, 0/5, at equal latency (16 ms p50).
> Our one death came with no model error (it matched the planner on every decision before it), while each of CLM's followed Unsafe picks.
> Day 2 also found that label reading depends on the seed and appears with *repeated passes*, not more unique data
> (1M/3M pairs: 5 of 8 runs beat CLM; 6M/10M: 0 of 6). Validation loss picks bad checkpoints, so checkpoints are
> selected by a replay probe plus cached-vector game play on validation seeds.
> The Gemma results below stand as the encoder ablation.

## What the project is

A reimplementation of Contrastive-LM's CLM ("System One" Choice/Noul/Score API) on **Gemma 4 12B** instead of
Qwen3-8B. The frozen encoder's last-token hidden state (3840-d, L2-normalised) feeds two projection MLPs, a state
head and an action head (3840→1536→512). They are trained with InfoNCE, and a (state, candidate) score is the scaled
cosine of their outputs.

| Stage | Data | Checkpoint |
|---|---|---|
| 1 | Nemotron-CC HQA, document + question → answer, 3M pairs | `stage1_head_training_3m_lr3e5/best.pt` |
| 2 | Stage 1's first 1M pairs + 3 Gemini hard negatives each (`stage2_cache_aligned`) | `stage2_head_training_v2/best.pt` (new) |
| 3 | neulab/adp-v2 agent trajectories, 247,357 train / 2,643 val | `stage3_head_training_now/best.pt` |

## Training: corrected numbers

**Stage 1** (`stage1_head_training_3m_lr3e5/history.json`)
- Validation top-1 peaked at **75.6%**, not 86.4%. After about epoch 106 the logged top-1 drops to ~0.06% while
  validation loss keeps falling, so the metric changed or broke there. Every top-1 number after that point is invalid.
- Final validation loss is 0.856. Final **training** loss is 1.27. They are not both 0.856.
- In-batch top-1 on the Stage 2 validation questions (9,847, batch 512): 83.1%.

**Stage 2**: retrained 2026-11-26 with a fixed `train_stage2.py` (`logs/stage2_v2.log`)
- The old script (a) loaded the action head's weights into both heads, (b) measured accuracy as `argmax == 0` for
  every row (that is where the old "~5%" came from), (c) defaulted to `stage2_cache`, whose negatives are reversed
  within each document and so belong to other questions, and (d) let the Stage 1 epoch number decide how many
  epochs ran.
- From Stage 1 heads, 3 epochs, batch 512, lr 1e-4. Hard-negative accuracy **68.9% → 76.2%** (best.pt, epoch 1;
  epoch 3 reached 77.0% at higher loss). In-batch top-1 fell 83.1% → 72.1%.

**Stage 3** (`stage3_training.log`, `train_stage3.py`)
- "85% train vs 8% val" is **not overfitting**. Training accuracy is top-1 among 16 in-batch candidates (chance
  6.25%). Validation is top-1 among all 2,643 validation samples at once (chance 0.04%). The two can't be compared.
  To check overfitting, evaluate validation in batches of 16.
- The sample count is 250K, not 314K.

## T-Rex benchmark: what actually holds

Details and every table: `official_benchmark/results/LABELED_SUMMARY.md`.

**The old headline results were artifacts:**
- With the shield on, even always_run survives 5/5 with a score of 697 (`honest_always_run_on.json`). The emergency
  shield acts on almost every obstacle and throws away ~98% of answers. Shield-on survival and agreement say
  nothing about the model.
- The old System One backend ignored the planner's option texts and scored three fixed sentences, so it wasn't
  answering the question CLM answers. `benchmark_honest.py` now uses CLM's own `build_pairs` layout
  (`--candidates labeled`, default).
- The old CLM reference (79.5%, 2/5) used an HTTP server, 6 requests in flight, and the shield on. Not like for like.

**Like for like (same harness and backend, shield off, 5 seeds × 60 s):**

| Model | Deaths | Mean best | Agreement | Agreement when threatened | Picks Unsafe when it matters |
|---|---|---|---|---|---|
| CLM-v0.1-8B | 22–29 | 164–191 | 87% | 84% | 8% |
| Stage 1 | 45 | 47 | 68% | 16% | **85%** |
| Stage 2 | 45 | 63 | 25% | — | — |
| Stage 3 | 42 | 73–76 | 18–19% | 25% | 39% |
| random (old backend) | 47 | 48 | 53% | — | — |

- **Every death is a decision error.** In every case the last applied answer was an option the planner had labelled
  Unsafe. Answers were never late. In lockstep (no latency pressure) Stage 1 dies *more* (60), and CLM about the
  same (22).
- **Stage 1 reads the safety labels backwards**, and no wording fixes it (`probe_labels.py`). CLM ranks the safe
  text first in 100% of probe states for every wording that states safety. Our heads react to individual words.
- Stage 2 and 3 lost what label-reading Stage 1 had. Q&A validation gains (Stage 2) did not carry over.
- Gemma takes ~50 ms to encode against Qwen's ~26 ms. That doesn't explain the deaths today, but it will matter later.

## Recommendations

1. Build a held-out-safe **criteria-following Choice dataset** (option descriptions decide the answer, with
   negated-label hard negatives) and train on it, starting from Stage 1. That is the missing skill.
2. Keep T-Rex out of training. Evaluate every checkpoint with `probe_labels.py` plus a shield-off labeled T-Rex run.
3. Fix the Stage 1 history's top-1 metric and Stage 3's validation batching so the training curves mean something.

## Tooling added or changed (2026-11-26/27)

- `train_stage2.py`: rewritten (fixes above, resumable, logs baseline and per-epoch metrics).
- `official_benchmark/benchmark_honest.py`: `--candidates labeled|fixed`; `--policy clm` (Qwen3-8B with the official
  heads); `--policy stage2`; `--checkpoint`; `--trace DIR`; `--encoder-device/--head-device`. `--inflight` is now
  honoured (default 1); `--model X` no longer silently plays always_run; reported model time includes encoding.
  The previous version is saved as `benchmark_honest.py.pre_labels`.
- `official_benchmark/analyze_crashes.py`: classifies each death from the traces.
- `official_benchmark/probe_labels.py`: text-only test of safe vs unsafe wording.
- `run_honest_benchmark.py`: rewritten to drive `benchmark_honest.py` for any set of policies (including `clm`) and shield on/off.
- Cleanup (2026-11-27): deleted `stage2_cache/` (misaligned negatives, 22 GB), `stage2_head_training/` (buggy
  script), `stage3_head_training_{debug,test,new}/`, `benchmark_simple_backup.py`, `benchmark_honest.py.bak`.
  Moved `benchmark_simple.py`, `benchmark_stage1.py` and `benchmark_systemone.py` to `official_benchmark/old/`.
