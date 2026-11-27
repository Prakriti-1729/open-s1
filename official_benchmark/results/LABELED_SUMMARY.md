# T-Rex benchmark: labeled candidates, same harness for every model (2026-11-26)

All runs: `benchmark_honest.py`, 5 seeds × 60 s real time, original course, `labeled` prompt,
1 request in flight, Gemma or Qwen encoder on GPU 1, heads on GPU 0. Every model goes through the
same backend: the state head sees `facts + "\n\n" + instructions` and the action head sees each option's
planner text (`"Safe. Clears the cactus. Best."`, `"Unsafe. … Collision."`), exactly as
`clm.schema.build_pairs` lays them out for the CLM server. Results files are `labeled_<model>_{off,on}.json`.

## Main result: shield off (the model's answer stands)

| Model | Checkpoint | Deaths | Mean best score | Agreement with planner | Model ms p50 | Latency ms p50 |
|---|---|---|---|---|---|---|
| **CLM-v0.1-8B** (Qwen3-8B) | `CLM_v0.1-8B.pt` | **22** | **191.4** | **87.3%** | 27.8 | 39.3 |
| Stage 1 (Gemma 4 12B) | `stage1_head_training_3m_lr3e5/best.pt` | 45 | 47.0 | 67.9% | 58.5 | 69.3 |
| Stage 2 (Gemma) | `stage2_head_training_v2/best.pt` | 45 | 62.8 | 24.6% | 52.5 | 62.7 |
| Stage 3 (Gemma) | `stage3_head_training_now/best.pt` | 42 | 72.8 | 19.0% | 57.7 | 67.1 |

Earlier baselines from the old backend (no labels, shield off; `honest_*_off.json`): random 47 deaths / 48.4,
always_jump 45 / 68.6.

No model survives a full 60 s with the shield off. CLM dies about half as often as our models and agrees with
the planner 87% of the time. Of our models, only Stage 1 reads the Safe/Unsafe labels at all (68%). Stage 2 and
Stage 3 agree with the planner *less* often than random choice, so the later training stages destroyed the
ability to use the option text. Their slightly higher scores than Stage 1 most likely come from defaulting to an
action that happens to survive a little longer, not from reading the situation. The traced runs check this.

## Shield on: do not use these numbers to compare models

| Model | Survived | Mean best | "Agreement" | Accepted answers / run | Discarded answers (5 runs) | Emergency saves |
|---|---|---|---|---|---|---|
| CLM-v0.1-8B | 5/5 | 697 | 95.4% | 138 | 8,126 | 232 |
| Stage 1 | 5/5 | 697 | 85.7% | 89 | 4,776 | 232 |
| Stage 2 | 5/5 | 700 | 1.1% | 70 | 4,845 | 234 |
| Stage 3 | 5/5 | 697 | 74.5% | 85 | 4,787 | 232 |
| always_run (old backend) | 5/5 | 697 | 73.9% | — | — | — |

With the shield on, the emergency check acts on essentially every obstacle (~232 times in 5 runs for every
model), and almost every answer is thrown away because the state moved before it landed. "Agreement" is then
measured on the small, unusual set of answers that survive, so it isn't comparable with the shield-off number.
Even always_run survives 5/5.

## Differences from the earlier CLM reference run (`qwen_trex_5seeds_60s.json`)

That run used an HTTP server in the notebook with 6 requests in flight (latency 133 ms, model 71.7 ms) and the
shield on: 2/5 survived, 79.5% agreement. Here CLM runs in-process with 1 request in flight (28 ms model,
39 ms latency). The numbers in this file are the like-for-like comparison. The old one isn't.

## Notes

- Gemma 4 12B encodes about 2× slower than Qwen3-8B (≈ 55 vs 28 ms per state), so our models also get fewer,
  later answers in real time. The lockstep runs (`lockstep_*`) separate decision quality from latency.
- Stage 2 (v2) improved hard-negative accuracy on the Q&A validation set (68.9% → 76.2% at best.pt), but on T-Rex
  it reads the labels far worse than Stage 1. The Q&A metric does not predict this task.
- Every process prints `terminate called without an active exception` / `Aborted` at exit. That is thread
  teardown after the JSON is written. The results are complete.

---

# Why the models die (traced runs, 2026-11-27, GPU 0 to themselves)

Files: `traced_*_off.json`, `lockstep_*_off.json`, per-seed traces in `traces/`, classifier `../analyze_crashes.py`,
output `death_analysis.json`. Rerun on GPU 0 with nothing else on it. The first traced attempt on GPU 1 overlapped
another user's training jobs and was thrown away.

## Real time vs lockstep (the game freezes while the model answers)

| Model | Deaths, real time | Deaths, lockstep 6 | Agreement, all states | Agreement **when an obstacle threatens** |
|---|---|---|---|---|
| CLM-v0.1-8B | 29 | 22 | 87.4% | **84.2%** (lockstep 92.0%) |
| Stage 1 | 45 | 60 | 68.2% | **16.0%** (lockstep 18.4%) |
| Stage 3 | 42 | — | 18.0% | 25.3% |

Removing latency does not help Stage 1: it dies more in lockstep. Latency is not the problem.
Answers landed on time (median 2–4 frames, matching what the planner assumed), and there were 0 late discards per death.

## Death causes (last applied answer before each crash)

| Model | Deaths | Picked an option labelled Unsafe | Followed the planner and still died | No fresh answer |
|---|---|---|---|---|
| CLM | 29 | 29 (100%) | 0 | 0 |
| Stage 1 | 45 | 45 (100%) | 0 | 0 |
| Stage 3 | 42 | 40 (95%) | 2 | 0 |

Every death is a decision error. Stage 1's 68% overall agreement comes from states where every option is safe.

## The decisions that matter: some options Safe, some Unsafe

| Model | Such decisions | Top choice = Unsafe | Top choice = planner's Best | Probability on Unsafe options |
|---|---|---|---|---|
| CLM (real time) | 909 | **8.3%** | 42.1% | 31.5% |
| CLM (lockstep) | 645 | 6.7% | 57.5% | 26.9% |
| Stage 1 (real time) | 96 | **85.4%** | 5.2% | 82.0% |
| Stage 1 (lockstep) | 68 | 88.2% | 11.8% | 83.1% |
| Stage 3 (real time) | 278 | 38.5% | 3.2% | 45.8% |

Stage 1 doesn't just fail to read the labels, it reads them backwards: when the choice matters it picks the Unsafe
option 85–88% of the time. A typical crash: "Safe. Clears the large cactus. Best." gets 0.4% and the two identical
"Unsafe. Hits the large cactus. Collision." options get 49.8% each.

## Wording probe (`../probe_labels.py`, `label_probe.json`)

Fraction of 54 synthetic states (9 obstacle types × 6 distances) where the safe text outscores the unsafe one
(50% = can't tell them apart, below 50% = backwards):

| Wording (safe vs unsafe) | Stage 1 | Stage 2 | Stage 3 | CLM |
|---|---|---|---|---|
| "Safe. Clears the X. Best." vs "Unsafe. Hits the X. Collision." (harness) | 35% | 78% | 52% | **100%** |
| "Safe." vs "Unsafe." | **0%** | 0% | 100% | 100% |
| "Best." vs "Collision." | 100% | 70% | 74% | 100% |
| "This avoids the X safely." vs "This crashes into the X." | 31% | 44% | 56% | 100% |
| guided-prompt wording | 0% | 44% | 4% | 100% |
| "Clears the X." vs "Hits the X." (no safety words) | 0% | 0% | 0% | 0% |

CLM gets safety right in every wording that states it. Our heads react to individual words (Stage 1 likes "Best" and
"Unsafe", Stage 3 likes "Safe") and none understands the meaning. No rewording rescues them, so the fix has to come
from training data, not the prompt. Our data (Nemotron Q&A extraction, adp-v2 trajectories) never asks
"pick the option whose description satisfies the instruction", and that is exactly what a System One Choice question
with criteria is.

## What to change in training

1. Add a generic **criteria-following Choice dataset**: many domains; state = context + instruction; candidates =
   option descriptions where the right one is identified by its description ("safe", "correct", "matches the
   policy", "refund-eligible"…). Hard negatives: the same description with the label negated or swapped. That
   directly targets the Safe/Unsafe inversion.
2. Keep T-Rex **held out**. Don't train on planner traces, or the benchmark stops measuring general behaviour.
3. Add `probe_labels.py` and a shield-off T-Rex run to every checkpoint's evaluation. The Q&A validation metrics
   (Stage 2's 76% hard-negative accuracy) do not predict this ability at all.
4. Encoder speed: Gemma 4 12B takes ~50 ms against Qwen3-8B's ~26 ms. Lockstep shows this isn't what kills us now,
   but it will matter once decisions are right.
