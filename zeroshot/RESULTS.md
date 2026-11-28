# Zero-shot benchmark suite: our System One models vs CLM-v0.1-8B (2026-11-28)

No model was trained on any of these benchmarks: every number is zero-shot from existing checkpoints.
Harness: `run_suite.py` (shared scorer `scorer.py`; identical inputs, candidates and truncation for every model),
`deepswe_clm.py`. Raw results: `results/*.json`.

**Harness check.** CLM's reference head gets **13.47%** on Banking77 here (CLM's published zero-shot: 13.4%), and
CLM's DeepSWE fine-tuned head reproduces its published **81.58%** (31/38) on DeepSWE.

| Benchmark (metric) | CLM-v0.1-8B | **Gemma L36** (our T-Rex model) | Gemma 3M + HN (last layer) | Qwen control 3M + HN | Chance / random |
|---|---|---|---|---|---|
| T-Rex, lockstep, test seeds (deaths, lower is better) | 22 | **0** | 41 | 0 | |
| T-Rex, real time, test seeds (deaths) | 25 | **8** | | 1 (Day 2; CLM 20 that run) | |
| SWE-bench Verified Bo3, Gemini-3-flash (% resolved picked) | 65.0 | 67.0 | **68.0** | 63.0 | 66.7 (oracle 73.0) |
| SWE-bench Verified, AUROC for resolved | 0.366 | 0.451 | **0.475** | 0.463 | 0.5 |
| DeepSWE Bo4, 38 held-out tasks (%) | 71.1 zero-shot (81.6 fine-tuned) | n/a | n/a | n/a | 73.7 (oracle 89.5) |
| Banking77, 77 intents (accuracy %) | **13.5** | 1.7 | 9.1 | 6.2 | 1.3 |
| BFCL v3 `multiple`, function selection (%) | **94.0** | 49.5 | 88.0 | 76.0 | 38.4 |
| BFCL v3 `live_multiple`, function selection (%) | **69.0** | 35.2 | 53.1 | 38.5 | 30.2 |
| Nemotron Q&A, held-out, pool of 1,992 (recall@1 %) | **71.3** | 9.3 | 70.8 | 49.6 | 0.05 |
| Nemotron Q&A, recall@5 / MRR | 89.5 / 0.795 | 22.1 / 0.169 | **90.2 / 0.796** | 76.4 / 0.615 | |
| Nemotron Q&A, same-document choice (%) | **87.2** | 68.0 | 84.8 | 82.9 | 12.5 |

Models: `layer_gemma_L36_s0/best_replay.pt` (200K pairs, Gemma layer 36, chosen by T-Rex validation games);
`stage2g_hn_s0/epoch006.pt` (3M pairs + hard negatives, Gemma last layer); `stage2q_hn_improve/epoch006.pt`
(3M pairs + hard negatives on CLM's Qwen3-8B embeddings). CLM-v0.1-8B: 60M pairs, 30M hard negatives, 1M agent
trajectories.

## What it means

- **The T-Rex winner is a specialist.** Gemma L36 beats CLM on T-Rex (0 vs 22, 8 vs 25) but is near chance on
  Banking77 and BFCL and weak at Q&A retrieval (9% recall@1; its own training log says 8%: it was chosen at epoch 9
  of a 200K-pair run for reading game labels, not for retrieval).
- **Gemma 4 12B is the better encoder per training pair.** On the same 3M-pair recipe, Gemma (last layer) beats the
  Qwen control on every non-game benchmark: BFCL 88 vs 76 and 53 vs 39, Banking77 9.1 vs 6.2, Q&A 70.8 vs 49.6.
  It ties CLM on held-out Q&A retrieval (70.8 vs 71.3 recall@1; 90.2 vs 89.5 recall@5) with 1/20 of CLM's data.
- **CLM still leads on breadth** (BFCL, Banking77), which fits its much larger and more varied data (hard negatives
  at 30M, 1M agent traces). The Nemotron Q&A pairs may be in CLM's pretraining set; they are held out for ours.
- **No model is a zero-shot SWE verifier.** All four sit within ±3 points of random best-of-3 (100 tasks, so ±3
  tasks), with AUROC below 0.5. On DeepSWE, CLM zero-shot (71.1) is below random (73.7); its 81.6 needs a head
  fine-tuned on DeepSWE trajectories. Gemma can't be scored on DeepSWE: only Qwen3-8B embeddings are published.
- **No single checkpoint does everything yet.** Layer 36 gives T-Rex label reading; 3M pairs give general retrieval.
  Combining them (3M pairs at layer 36) is the obvious next run, but that's new encoding and training.

## Protocol details

- State max 2048 tokens (left-truncated), action max 128 (Banking77, Q&A), 256 (BFCL), 512 (SWE), right-truncated.
- SWE step = each of the final 12 assistant turns; state = task (first 3,000 chars of the issue) + the last 6,000
  chars of history; action = the assistant text plus its tool calls. Trajectory score = mean step cosine.
  Best-of-N uses the exact expectation with uniform tie-breaking from CLM's `evaluation/bon_eval.py`.
- BFCL: our function-selection proxy (choose the gold function among those offered), not BFCL's AST argument check;
  1 `live_multiple` item without a published answer skipped.
- Data: `zeroshot_data/` (gitignored): PolyAI/banking77, gorilla-llm/Berkeley-Function-Calling-Leaderboard,
  tarsur385/swe-verified-gemini3-flash-trajectories, tarsur385/deepswe-prm-embeddings-8k.
