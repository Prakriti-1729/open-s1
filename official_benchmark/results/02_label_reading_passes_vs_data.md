# Experiment 2: a game-faithful probe, cheap game evaluation, and what makes heads read labels (2026-11-27)

Everything here uses CLM's published Qwen3-8B embeddings (`Contrastive-LM/CLM-v0.1-Pretrain-Nemotron`), so
our heads and CLM's heads sit on the **same frozen encoder** and differ only in head training. T-Rex never
enters training. Game numbers are lockstep 6 (the game waits for each answer, so latency plays no part),
shield off, labelled prompt, 60 s per seed.

## Headline

| Lockstep T-Rex, held-out test seeds 0-4 | Training data | Deaths | Runs survived |
|---|---|---|---|
| CLM-v0.1-8B (official heads) | ~60M Q&A pairs + ~30M hard negatives + ~1M agent trajectories | 22 | 0/5 |
| **ours, 3M pairs, then 6 epochs on hard negatives** (`stage2q_hn_improve`, final epoch) | 3M Q&A pairs + their 27M published hard negatives | **0** | **5/5** |
| same model, **real time** (§5) | | 1 | 4/5 |
| CLM, **real time** (§5) | | 20 | 0/5 |
| ours, 3M pairs only (rerun, epoch 45) | 3M Q&A pairs | 2 | 3/5 |
| ours, 1M pairs × 144 epochs (seed 0) | 1M Q&A pairs | 4 | 3/5 |

The hard-negative model never dies in the 10 games (5 validation, 5 test), at **every** mid-training epoch.
It agrees with the planner 92% of the time (CLM: 88%). Each game ends at the 60 s limit with the same score (697),
and the replay probe reads 1.00 on every danger pattern. Its *starting point* was chosen on T-Rex: the
replay probe picked a Stage 1 epoch from one seed. Nothing after that was: the final mid-training epoch was used as is.

Without hard negatives, 5 of 8 runs at 1M–3M pairs beat CLM on the test seeds (§3), but which ones is seed
luck and checkpoint selection. Checkpoints are **selected on T-Rex**: replay probe plus validation seeds
100–104. CLM, as far as we know, was not.

Taken together:
- The label-reading skill can be learned from 1/20 of CLM's Q&A data.
- Hard negatives make it solid once a run has learned it.
- Hard negatives don't create it in a run that never learned it (§4).

## 1. Tooling built today

- **Replay probe** (`official_benchmark/collect_replay.py`, `replay_probe.py`).
  - The planner plays T-Rex, mixing in random and late actions so it also reaches states a weak model reaches.
  - Every real question and its labelled options are recorded: 2,074 unique questions from 29K asked, 48 seeds.
  - Each is encoded once per encoder. After that, scoring a checkpoint takes the heads alone (< 1 s), and
    `train_stage1.py --replay` scores it every epoch.
  - Scores are broken down by *danger pattern*, meaning which options are Unsafe.
- **Cached-vector games** (`benchmark_honest.py --vector-cache`, `game_sweep.py`).
  - The encoder is frozen, so its output depends only on the text; vectors are stored keyed by text.
  - In lockstep, results are identical with and without the cache (checked).
  - Once ~2,900 game texts are cached, a 5-seed game evaluation costs ~8 CPU-minutes and no encoder.
  - `game_sweep.py` runs 10+ checkpoints in parallel and can pick a run's top epochs by replay score.
- **Trainer additions** (`train_stage1.py`):
  - `--seed`, `--save-every`, and a `best_replay.pt` checkpoint kept next to `best.pt`.
  - Preallocated loading, so 10M pairs = 164 GB of RAM without a concatenation spike.
  - `--hardneg`: CLM's published hard negatives, memory-mapped and row-aligned, read with 16 threads
    (4.4 min per epoch instead of 14).

## 2. What the probe showed about the models

Models don't read the labels; each settles on fixed habits:
- Gemma Stage 1 ducks when only jump is safe.
- The Experiment 1 Qwen heads duck in the air when ducking is the unsafe option.

Whether a habit looks right depends on which option happens to be unsafe. That's why Experiment 1's 54-state
probe, which only tested one pattern, misled us. The probe reproduces the game traces pattern by pattern.

Label reading, when a run learns it, is **decisive, not a near-tie**. On danger questions the best
checkpoint prefers the safe option by a median of +2.5 logits; CLM's margin is +0.5. Failed runs are
just as confident the other way (−1.2): the data doesn't settle the direction, and each seed picks one.

The static probe is a screen, not a selector. Game errors compound: a model that waits when it should
jump then meets a must-jump-now state. For example, Gemma Stage 2 scores 0.81 on the probe but dies 59 times.
So checkpoints are chosen by **game play on validation seeds 100–104**. Those agree with test seeds 0–4
within a few deaths (CLM 23 vs 22, Experiment 1 epoch 30 34 vs 31, final epoch 60 vs 60).

**Validation loss picks the wrong checkpoint.** In the Experiment 1 run, best validation loss is the final epoch
(60 deaths). The game-selected epoch 30 of the same run dies 31 times.

## 3. Data size vs passes (same ~144M training samples per run)

![test deaths vs unique pairs](../figures/data_vs_passes.png)

Validation-selected checkpoint per run, test-seed deaths (CLM = 22):

| Unique pairs | Epochs | Runs | Test deaths per run | Beat CLM |
|---|---|---|---|---|
| 1M | 144 | 3 | **4**, 19, 41 | 2/3 |
| 3M | 48 | 5 | **2**, 12, 16, 31, 38 | 3/5 |
| 6M | 24 | 3 | 43, 59, 60 | 0/3 |
| 10M | 15 | 3 | 44, 46, 43 | 0/3 |

Lower validation loss comes with more unique data (3M 1.06 → 6M 0.95 → 10M 0.91), but **label reading
doesn't**. In every 3M run that learned it, it appeared after 25–40 passes over the same pairs. The 1M
runs got it with even more passes. The 6M and 10M runs never got enough passes.

The skill tracks repetition, not data size. In a fixed budget, it comes from training on fewer pairs for
more epochs. CLM, presumably, gets it from scale plus mid- and post-training instead.

## 4. Hard-negative mid-training (CLM's recipe, published negatives)

`train_stage1.py --hardneg qwen_hardneg_cache --hard-neg-weight 2`, 6 epochs at 3e-5 on the 3M pairs the
published negatives are aligned with (10 negatives per pair, 95.5% of pairs have at least one).

| Start checkpoint | Before (test deaths) | After, validation seeds (per epoch 1–6) | After, test seeds |
|---|---|---|---|
| best 3M run (`stage1_qwen_3m_replay/best_replay.pt`) | 2 | **0, 0, 0, 0, 0, 0** (5/5 survive each) | **0** (epoch 3 and epoch 6) |
| failed 3M run (Experiment 1 final epoch, `stage1_qwen_3m/latest.pt`) | 60 | 57, 47, 44, 43, 55, 51 | 43 (epoch 4) |

Hard negatives turn a model that reads labels most of the time into one that reads them every time. The
replay probe goes 0.96 → 1.00 and agreement 0.80 → 0.92, and it stays that way at every epoch.

In a run that learned the backwards direction, they help only partly (60 → 43). They sharpen whatever
reading the heads already have rather than set its direction. That fits CLM's order: pretrain first,
then hard negatives.

## 5. Real time (no lockstep), held-out test seeds 0-4

The game runs at full speed and does not wait for the model; a late answer is a late action. Each model had
one GPU to itself (ours on GPU 0, CLM on GPU 1, run side by side; no other jobs on either GPU during the run,
logged every 30 s in `results/realtime/contention.log`). Shield off, labelled prompt, 60 s per seed.

| Real time, test seeds 0-4 | Deaths | Runs survived | Agreement with planner | Decision latency p50 / p95 |
|---|---|---|---|---|
| CLM-v0.1-8B (official heads) | 20 (6, 5, 2, 2, 5) | 0/5 | 86.6% | 16.2 / 23-42 ms |
| **ours** (`stage2q_hn_improve/epoch006.pt`) | **1** (1, 0, 0, 0, 0) | **4/5** | **88.3%** | 16.4 / 28-48 ms |

- Latency is the same for both, as expected: same encoder, and the heads take ~0.4 ms.
- **Our one death is not a decision error.** In the 47 decisions before it (seed 0, frame 1471),
  the model agreed with the planner every time and never picked an Unsafe option. It jumped when
  the planner said jump, and the jump landed on a 3-cactus group. With answers 1-2 frames old, the
  planner's own Safe labels were off by a frame.
- **Every one of CLM's 20 deaths follows decision errors.** In the 40 frames before each crash, CLM
  picked an Unsafe-labelled option 2-21 times and disagreed with the planner 3-50 times.

Lockstep vs real time: CLM 22 → 20 deaths, ours 0 → 1. The lockstep result carries over.

## Caveats

- **Real time was one 5-seed run per model** (§5). It agrees with lockstep, but it is a single sample of timing noise.
- **Five 60 s seeds per evaluation.** Deaths cap at 12 per seed, and differences of a few deaths are noise.
- **Selection is on the task.** The test seeds are untouched, but choosing 1 of ~50 checkpoints on T-Rex is a
  mild form of tuning to it.
- **Few seeds per data size.** The trend is consistent (0 of 6 runs at 6M/10M come close), but the counts are small.

## Files

- Runs:
  - `stage1_qwen_1m_s{0,1,2}`, `stage1_qwen_3m{,_replay,_s0,_s1,_s2}`
  - `stage1_qwen_6m{,_s1,_s2}`, `stage1_qwen_10m{,_s1,_s2}`
  - `stage2q_hn_{rescue,improve}` (hard-negative mid-training; the best model is `stage2q_hn_improve/epoch006.pt`)
- Sweeps:
  - `results/sweep_*.json`; per-checkpoint traces in `results/traces/sweeps/`
  - test seeds in `results/sweep_test_seeds.json`
- Probe: `results/replay_probe.json`, `replay_cache_{qwen,gemma}.pt`, `results/replay_eval_{qwen,gemma}.json`
- Vector caches: `official_benchmark/vcache/{qwen,gemma}.pt`
- Real time: `results/realtime/{ours_hn_improve_e6,clm}.json`, traces in `results/traces/realtime/{ours,clm}/`
