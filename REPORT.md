# open-s1: findings

An independent, open attempt to rebuild a "System 1" choice model, in the style of Contrastive-LM's CLM-v0.1-8B,
on **Gemma 4 12B**, and to measure carefully where it matches CLM and where it doesn't.
This report is organized by finding. Every number comes from a file in this repo, cited inline. The chronological
experiment logs these findings come from are in `official_benchmark/results/0{1..5}_*.md`, `zeroshot/RESULTS.md`
and `official_benchmark/results/LABELED_SUMMARY.md`.

## Contents

1. [The system](#1-the-system)
2. [How models are evaluated](#2-how-models-are-evaluated)
3. [Where the Gemma model stands](#3-where-the-gemma-model-stands)
4. [Finding: the old benchmark numbers were artifacts](#4-finding-the-old-benchmark-numbers-were-artifacts)
5. [Finding: our models read the safety labels backwards](#5-finding-our-models-read-the-safety-labels-backwards)
6. [Finding: label reading comes from repeated passes, not more data](#6-finding-label-reading-comes-from-repeated-passes-not-more-data)
7. [Finding: the encoder layer matters more than the training tricks](#7-finding-the-encoder-layer-matters-more-than-the-training-tricks)
8. [Finding: hard negatives sharpen, they don't fix](#8-finding-hard-negatives-sharpen-they-dont-fix)
9. [Finding: validation loss picks the wrong checkpoints](#9-finding-validation-loss-picks-the-wrong-checkpoints)
10. [Finding: game specialists aren't general models](#10-finding-game-specialists-arent-general-models)
11. [Real-time play and latency](#11-real-time-play-and-latency)
12. [Training-pipeline bugs found and fixed](#12-training-pipeline-bugs-found-and-fixed)
13. [Limitations](#13-limitations)
14. [What I'd do next](#14-what-id-do-next)

## 1. The system

A **frozen LLM encoder** turns text into a vector: the last-token hidden state, L2-normalized (3840-d for Gemma 4 12B,
4096-d for Qwen3-8B). There are two small MLP **projection heads**, a state head and an action head
(3840 → 1536 → 512). Given a situation and a list of candidate actions, the score of each candidate is the scaled
cosine between the state embedding and that candidate's embedding. The highest score wins. Only the heads are trained,
with InfoNCE (`train_stage1.py`).

| Stage | Data | Trainer |
|---|---|---|
| Pretraining | Nemotron-CC HQA, document + question → answer, 200K to 10M pairs | `train_stage1.py` |
| Hard negatives | the same pairs plus 3 (Gemma) or 10 (Qwen, CLM's published) hard negatives each | `train_stage1.py --hardneg` |
| Agent trajectories | neulab/adp-v2, 247K train / 2.6K val | `train_stage3.py` |

Two encoders run through the same code:
- **Gemma 4 12B**, the project's target. I encoded the pairs myself (`encode_layers.py`, `encode_l36_3m.py`; 22.3
  GPU-hours for the 3M-pair layer-36 set, `logs/gpu_hours_l36.tsv`).
- **Qwen3-8B**, a **control**. It uses CLM's published embeddings, so our heads and CLM's heads sit on the same frozen
  encoder and differ only in head training.

## 2. How models are evaluated

**T-Rex.** A deterministic Python clone of Chrome's dinosaur game. At each decision a physics planner labels every
action (`jump`, `duck`, `run`) Safe or Unsafe and marks one Best. The model has to pick from those labelled options.
I report deaths summed over 5 seeds × 60 s, usually in *lockstep*, where the game waits for each answer, so only the
decision counts. Shield off (see §4).

**Tools built for fast and honest evaluation:**
- **Replay probe** (`official_benchmark/collect_replay.py`, `replay_probe.py`): 2,074 real game questions recorded
  from the planner (with random and late actions mixed in), encoded once. Scoring a checkpoint then needs only the
  heads (< 1 s). Results are broken down by *danger pattern*, meaning which options are Unsafe. `train_stage1.py --replay`
  runs it every epoch.
- **Cached-vector games** (`benchmark_honest.py --vector-cache`, `game_sweep.py`): the encoder is frozen, so vectors
  are cached by text. In lockstep, results are identical with and without the cache (checked). A 5-seed evaluation
  costs ~8 CPU-minutes, and `game_sweep.py` runs 10+ checkpoints in parallel.
- **Zero-shot suite** (`zeroshot/run_suite.py`, `zeroshot/scorer.py`): Banking77, BFCL v3 function selection,
  held-out Nemotron Q&A retrieval, SWE-bench best-of-3, with identical inputs and truncation for every model. Harness
  check: it reproduces CLM's published Banking77 (13.47% vs 13.4%) and DeepSWE (81.58%) numbers.
- **Scorecard** (`zeroshot/scorecard.py`): the selection metric. Four families (T-Rex, Banking77, BFCL, Q&A), each
  scored as the *fraction of CLM's lift over chance* (1.0 = CLM, 0 = chance). The composite is their mean, each
  clipped to [0, 1], so beating CLM at one task can't hide chance at another.
  - Checkpoints are **chosen on a dev split** (T-Rex seeds 100–119, Banking77 train, BFCL dev half, one Q&A pool).
  - They are **reported on a test split** (T-Rex seeds 0–4, Banking77 test, BFCL test half, a fresh Q&A pool with no
    shared documents).
  - Tables: `zeroshot/SCORECARD_dev.md` (173 systems), `zeroshot/SCORECARD_test.md`.

## 3. Where the Gemma model stands

Test split (`zeroshot/SCORECARD_test.md`):

| System | Composite | T-Rex deaths | Banking77 % | BFCL % | Q&A recall@1 % |
|---|---|---|---|---|---|
| CLM-v0.1-8B (60M pairs + 30M hard negatives + 1M trajectories) | 1.00 | 22 | 13.5 | 80.4 | 68.0 |
| **Gemma 4 12B, 3M pairs + hard negatives** (`stage2g_hn_s0/epoch006.pt`) | **0.73** | 41 | 9.1 | 70.9 | **69.9** |
| Gemma 4 12B, 3M pairs (`stage1_gemma_3m_s0/best_replay.pt`) | 0.72 | 46 | 10.2 | 71.2 | 69.0 |
| Qwen3-8B control, 3M pairs (`stage1_qwen_3m_s2/epoch040.pt`) | 0.74 | **18** | 8.8 | 61.7 | 50.0 |
| Gemma layer 36, 200K pairs (`layer_gemma_L36_s0/best_replay.pt`) | 0.32 | **0** | 1.7 | 40.1 | 8.5 |
| Random / chance | 0 | 60 | 1.3 | 34.5 | 0.05 |

- The best general Gemma model gets **about three quarters of CLM's lift over chance**, with 1/20 of CLM's Q&A data.
- It **matches CLM on held-out Q&A retrieval** (69.9 vs 68.0 recall@1 on the fresh pool). It trails on T-Rex,
  Banking77 and BFCL.
- On dev, the top dozen Gemma checkpoints are within 0.04 of each other, inside the T-Rex noise. Using 20 dev seeds
  instead of 5 kept the ranking (`official_benchmark/results/05_gemma_hard_negatives_and_dev_seeds.md`).

## 4. Finding: the old benchmark numbers were artifacts

Before trusting any number, I audited the T-Rex harness (`official_benchmark/results/LABELED_SUMMARY.md`).

- **With the safety shield on, even `always_run` survives 5/5.** The shield's emergency check acts on almost every
  obstacle (~232 times per 5 runs for every model) and throws away ~98% of answers. Shield-on survival says nothing
  about the model, so every result in this report is shield off.
- **The original backend ignored the options.** It scored three fixed sentences instead of the planner's labelled
  options, so it wasn't answering the question CLM answers. `benchmark_honest.py` now builds requests exactly as CLM's
  server does (`--candidates labeled`).
- **The original CLM reference number** (79.5%, 2/5) came from a different setup: an HTTP server, 6 requests in flight,
  shield on. Rerun like for like, CLM gets 22 deaths.

## 5. Finding: our models read the safety labels backwards

Like for like, shield off, the first Gemma pipeline died twice as often as CLM (42–45 vs 22 deaths).

- **Every death is a decision error, not a timing error.** In every crash, the last applied answer was an option
  the planner had labelled Unsafe (`official_benchmark/analyze_crashes.py`). The T-Rex replay viewer in `demo/trex/`
  shows this decision by decision.
- **When the choice matters, Stage 1 picks the Unsafe-labelled option 85% of the time** (CLM: 8%).
- **No prompt wording fixes it** (`official_benchmark/probe_labels.py`). CLM ranks the safe text first in 100% of
  probe states for every wording. Our heads react to individual words.
- **Models settle on fixed habits instead of reading labels.** For example, one ducks whenever only jump is safe. Whether
  a habit looks right depends on which option happens to be unsafe, so a probe that tests one danger pattern misleads.
  That's why the replay probe breaks results down by pattern.
- **When a run learns label reading, it is confident, and so are the runs that learn it backwards.** On danger questions
  the best checkpoint prefers the safe option by a median of +2.5 logits (CLM: +0.5). Failed runs are just as sure the
  other way (−1.2). The data doesn't settle the direction; each seed picks one.

## 6. Finding: label reading comes from repeated passes, not more data

Qwen control, same budget of ~144M training samples per run, test-seed deaths of the validation-selected checkpoint
(CLM = 22; `official_benchmark/results/02_label_reading_passes_vs_data.md`):

![test deaths vs unique pairs](official_benchmark/figures/data_vs_passes.png)

| Unique pairs | Epochs | Test deaths per run | Beat CLM |
|---|---|---|---|
| 1M | 144 | 4, 19, 41 | 2/3 |
| 3M | 48 | 2, 12, 16, 31, 38 | 3/5 |
| 6M | 24 | 43, 59, 60 | 0/3 |
| 10M | 15 | 44, 46, 43 | 0/3 |

More unique data lowers validation loss (3M 1.06 → 10M 0.91) but **doesn't produce label reading**. In every run
that learned it, the skill appeared after 25–40 passes over the same pairs.

The same thing happens on Gemma (`official_benchmark/results/04_gemma_layer36_3m_and_scorecard.md`). Layer 36 at 200K pairs × 144 epochs
reads the labels, but layer 36 at 3M pairs × 48 epochs fails in all 3 seeds: 60–65 validation deaths, at random-policy
level (58). The 3M model does recover Q&A retrieval (70.5 recall@1 vs 9.3 at 200K). This looks like a narrow fit to the
label template, picked out by game-based checkpoint selection, rather than a capability that grows with data.

## 7. Finding: the encoder layer matters more than the training tricks

With the recipe and data held fixed, the Qwen control beat CLM on T-Rex in 3 of 5 runs at 3M pairs. Gemma 4 12B's last
layer got 0 of 18 checkpoints within 15 deaths of CLM, even though it learns Q&A retrieval as well as Qwen
(`official_benchmark/results/03_gemma_recipe_and_layer_test.md`).

To test whether the *last layer* was the problem, I re-encoded 200K pairs from Gemma's layers 24 and 36 of 48
(`encode_layers.py`). Its last-layer output matches the stored vectors, with cosine similarity 0.9996. Validation
deaths, same heads and schedule (CLM = 23):

| 200K pairs | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Gemma layer 36 | **0** | 20 | 36 |
| Gemma layer 24 | **0** | 60 | 44 |
| Gemma last layer | 59 | 55 | 33 |
| Qwen3-8B (control) | 44 | 28 | 30 |

- The best layer-36 model gets **0 deaths on the held-out test seeds** (CLM 22).
- Control: the same heads fed last-layer or layer-24 vectors die 65 times, so the heads really use what layer 36 carries.
- Seed variance is large (0 / 20 / 36), and the winner doesn't generalize beyond the game (§10).

## 8. Finding: hard negatives sharpen, they don't fix

Hard-negative training: 6 epochs, CLM's published negatives for Qwen and my own Gemini-generated ones for Gemma.

| Start checkpoint | Before (deaths) | After |
|---|---|---|
| Qwen, a run that reads labels | 2 (test) | **0** on validation at every epoch; 0 on test |
| Qwen, a run that reads them backwards | 60 (test) | 43 (test) |
| Gemma seed 0 | 44 (dev) | 39–41 (dev) |
| Gemma seed 1 | 52 (dev) | 51–54 (dev), and it lost some Banking77 |
| Gemma seed 2 | 48.8 (dev) | 48.2–49.0 (dev) |

Hard negatives turn a model that mostly reads labels into one that always does. They don't set the direction
of a run that learned it backwards, and they don't close Gemma's gap
(`official_benchmark/results/02_label_reading_passes_vs_data.md`, `05_gemma_hard_negatives_and_dev_seeds.md`).

## 9. Finding: validation loss picks the wrong checkpoints

In one Qwen run, the checkpoint with the best validation loss (the final epoch) dies 60 times. The game-selected
epoch 30 of the same run dies 31 times. The static probe is also only a screen: one Gemma checkpoint scores 0.81 on it
and dies 59 times, because game errors compound. So selection is by play on validation seeds, which agree with test
seeds to within a few deaths (CLM 23 vs 22).

## 10. Finding: game specialists aren't general models

The layer-36 model that beats CLM at T-Rex (0 vs 22 deaths) is near chance everywhere else: Banking77 1.7%, BFCL
40.1%, Q&A recall@1 8.5%. It ranks 131st of 173 systems on the dev scorecard. "Gemma beats CLM" is a T-Rex-only
result, which is why the project switched to the scorecard as its selection metric.

Other zero-shot results (`zeroshot/RESULTS.md`):
- **Per training pair, Gemma 4 12B is the better encoder off-game.** On the same 3M-pair recipe, Gemma (last layer)
  beats the Qwen control on BFCL `multiple` (88 vs 76), Banking77 (9.1 vs 6.2) and Q&A (70.8 vs 49.6).
- **No model is a zero-shot SWE verifier.** All are within ±3 points of random best-of-3, with AUROC below 0.5.
  CLM's 81.6% on DeepSWE needs a head fine-tuned on DeepSWE.

## 11. Real-time play and latency

In real time the game doesn't wait. Each model had one GPU to itself, and the runs were side by side, with GPU
contention logged in `official_benchmark/results/realtime/`.

| Test seeds 0–4, real time | Deaths | Survived | Agreement with planner | Latency p50 / p95 |
|---|---|---|---|---|
| CLM-v0.1-8B | 20–25 | 0/5 | 86.6–87.8% | 16 / 23–42 ms |
| Qwen control + hard negatives | 1 | 4/5 | 88% | 16 / 28–48 ms |
| Gemma layer 36 | 8 | 2/5 | 96% | 16 / 70 ms |

- 24 of CLM's 25 deaths follow an Unsafe pick.
- Only 3 of Gemma's 8 do. The other 5 follow slow decisions (> 50 ms): Gemma 4 12B encodes long states more slowly, and
  the benchmark still runs the full 48-layer forward pass even though only layer 36 is used. Real-time Gemma is a
  latency problem.

## 12. Training-pipeline bugs found and fixed

Before the experiments above, I audited the original pipeline (`archive/STATUS_2026-12-06.md`):
- **Stage 2 trainer** (`train_stage2.py`, rewritten):
  - It loaded the action head's weights into both heads.
  - It measured accuracy as `argmax == 0` for every row, which gave a meaningless "~5%".
  - Its default cache paired questions with negatives from other questions.
  - After the fix, hard-negative accuracy goes 68.9% → 76.2%.
- **Stage 1 metrics:** the logged top-1 broke after epoch ~106 (it fell to 0.06% while the loss kept falling), and an
  earlier report quoted a peak of 86.4% that was really 75.6%.
- **Stage 3 "overfitting":** "85% train vs 8% val" compared top-1 out of 16 in-batch candidates with top-1 out of
  2,643. These numbers can't be compared, so it wasn't evidence of overfitting.
- **Benchmark:** `--inflight` was ignored, and `--model X` silently played `always_run`.

The earlier reports containing the wrong claims are kept, unchanged, in `archive/`.

## 13. Limitations

- **Noise.** T-Rex evaluations use 5 seeds × 60 s (up to 12 deaths per seed), so differences of a few deaths are noise.
  The dev shortlist uses 20 seeds.
- **Selection on the task.** Choosing 1 of ~50 checkpoints by T-Rex play on validation seeds is a mild form of tuning
  to T-Rex, even with untouched test seeds. The scorecard reduces this but doesn't remove it.
- **Few seeds per configuration** (3–5), and seed variance is large.
- **Unequal hard negatives.** Gemma had 3 per pair on 1M pairs; Qwen had CLM's 10 per pair on 3M pairs.
- **Real-time results are one 5-seed run per model.**
- **Q&A contamination.** The Nemotron Q&A pairs may be in CLM's pretraining data. They are held out for our models.

## 14. What I'd do next

- **Faster real-time encoding:** stop the forward pass at layer 36. This should remove most of Gemma's real-time deaths.
- **Combine game skill and breadth:** a layer search on the 3M-pair set at fewer epochs, or more passes over a layer-36
  subset mixed with the general data.
- **Look at mechanisms rather than outcomes.** The backwards label reading (§5) is a clean target for interpretability.
  Probe which layers linearly encode "this option is labelled Unsafe", and find the direction the heads read it from.
  That would explain why layer 36 works and the last layer doesn't.
