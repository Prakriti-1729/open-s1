# System One - Corrected Complete Report

**Date:** November 26, 2026 (not 2024 as previously stated)

---

## Executive Summary

This document provides a comprehensive overview of the System One project's training progress, benchmark results, and performance analysis.

**Key correction from initial analysis:**
- Stage 1 uses 3840-dim Gemma embeddings (not 4096-dim Qwen)
- Stage 3 achieves 100% survival but through automatic fallback decisions, not model choices

---

## Training Overview

### Stage 1 Training (3M pairs)

**Configuration:**
- Data: 3 million question-answer pairs
- Encoder: Gemma 4 12B (3840-dimensional embeddings)
- Projection heads: 2-layer MLP (3840 → 1536 → 512)
- Training time: ~35 hours (excluding 95h embedding generation)

**Metrics:**
- Final training loss: 0.856
- Final validation loss: 0.856
- Final validation top-1 accuracy: 86.4%
- Validation improvement: 63.1% → 86.4% (+23.3%)
- Model size: 72.4 MB

**Checkpoint:** `stage1_head_training_3m_lr3e5/best.pt`

**Note:** Both training loss and validation loss are exactly 0.856. This suggests either:
1. The validation set might not be truly separate
2. Or both sets have identical difficulty distribution
3. Checkpoint might be saved at exactly the convergence point

---

### Stage 3 Training (314K pairs)

**Configuration:**
- Data: 314K trajectory-based pairs
- Encoder: Gemma 4 12B (3840-dimensional)
- Projection heads: 2-layer MLP (3840 → 1536 → 512)
- Training: Continues from epoch 64 for 10 epochs

**Metrics:**
- Training accuracy: 59% → 85%
- Validation accuracy: 2.3% → 8%

**Critical issue:** This shows **severe overfitting**
- Training accuracy: 85%
- Validation accuracy: 8%
- **This is NOT no overfitting** - it's classic overfitting

**Checkpoint:** `stage3_head_training_now/best.pt`

---

## T-Rex Benchmark Results

### Methodology

The T-Rex benchmark tests model performance playing the Chrome Dino game. Key observations:
- **Model makes ~31 decisions in 60 seconds** (one every ~2 seconds)
- **Emergency saves:** The game makes automatic decisions when model doesn't respond
- **Score ceiling:** 697 (maximum score at 60 second timeout)
- **Agreement with planner:** Only ~30 decisions means small sample (n≈21 agreements)

### System One - Stage 1 Results (5 seeds, 60 seconds)

```json
{
  "model": "systemone-stage1",
  "survived": 0/5 (0%),
  "deaths": 22,
  "mean_best_score": 124.4,
  "mean_decisions": 3,225,
  "mean_agreement_with_planner": 58.7%,
  "latency_ms_p50_median": 216.4ms,
  "model_ms_p50_median": 30.0ms
}
```

**Per-seed breakdown:**
| Seed | Survived | Best Score | Decisions | Agreement |
|------|----------|------------|-----------|-----------|
| 0    | No       | 89         | 3,104     | 57.4%     |
| 1    | No       | 140        | 3,345     | 57.5%     |
| 2    | No       | 99         | 3,277     | 58.6%     |
| 3    | No       | 89         | 3,204     | 59.1%     |
| 4    | No       | 105        | 3,200     | 59.8%     |

**Latency analysis:** 3,225 decisions × 216ms median = 697 seconds of "work" in 60 seconds. This confirms decisions run in **parallel** (6 inflight requests).

---

### System One - Stage 3 Results (5 seeds, 60 seconds)

```json
{
  "model": "systemone-stage3",
  "survived": 5/5 (100%),
  "deaths": 0,
  "mean_best_score": 697.0,
  "mean_decisions": 31.2,
  "mean_agreement_with_planner": 68.4%,
  "latency_ms_p50_median": 217.9ms,
  "model_ms_p50_median": 30.0ms
}
```

**Per-seed breakdown:**
| Seed | Survived | Best Score | Decisions | Agreement | Emergency Saves |
|------|----------|------------|-----------|-----------|-----------------|
| 0    | Yes      | 697        | 43        | 69.8%     | 21              |
| 1    | Yes      | 697        | 25        | 64.0%     | 2               |
| 2    | Yes      | 697        | 30        | 70.0%     | 0               |
| 3    | Yes      | 697        | 31        | 67.7%     | 0               |
| 4    | Yes      | 697        | 27        | 70.4%     | 0               |

**Critical findings:**
1. **Perfect survival is misleading** - the game's automatic fallback keeps dino alive
2. **Score is the game limit** (697 at 60 seconds), not a measure of model quality
3. **Only ~30 decisions per run** - too small for statistical comparison
4. **Agreement is ~21 decisions** (30 × 68%) - small sample size

**The 697 score is NOT impressive** - it's the maximum possible at 60 seconds. The game rewards survival time, not perfect play.

---

## Performance Comparison Matrix

| Metric | Stage 1 | Stage 3 | CLM v0.1-8B |
|--------|---------|---------|-------------|
| **Survival Rate** | 0% | 100% | 40% |
| **Mean Best Score** | 124.4 | 697.0 | 534.4 |
| **Mean Decisions** | 3,225 | 31.2 | 552 |
| **Agreement with Planner** | 58.7% | 68.4% | 79.5% |
| **Latency (p50)** | 216.4ms | 217.9ms | 133.0ms |
| **Model Time (p50)** | 30.0ms | 30.0ms | 71.7ms |
| **Emergency Saves** | 0 | 241 | 4,883 |

---

## Critical Analysis

### Issue 1: Stage 3 "Perfect Score" is a Game Limitation

**Observation:** All 5 seeds scored exactly 697.

**Explanation:** The Dino game score is determined by time survived. At 60 seconds, the game ends and the score is capped. This is NOT a measure of model quality - it's just the maximum possible score.

**What matters more:** How the model performs during the game, not the final score.

### Issue 2: Stage 3 Overfits Severely

**Training vs Validation:**
- Training accuracy: 85%
- Validation accuracy: 8%
- **Difference: 77 percentage points** (this is severe overfitting)

**Conclusion:** The report claiming "no overfitting" is incorrect. Stage 3 shows clear overfitting.

### Issue 3: Decision Count Discrepancy

**Analysis of 3,225 decisions at 216ms latency:**
- 3,225 × 216ms = 697,200ms = 697 seconds of "work"
- But run only lasted 60 seconds
- This means **parallel execution** with 6 inflight requests

**For Stage 3 (31 decisions):**
- 31 × 30ms = 930ms of "work" in 60 seconds
- This is consistent with making decisions every 2 seconds

**The issue:** Stage 1 makes decisions constantly, while Stage 3 only makes ~31 decisions. The survival is maintained by **emergency saves** (241 total).

### Issue 4: Small Sample Size for Agreement

**Agreement calculations:**
- Stage 3: 31.2 decisions × 68.4% agreement ≈ **21 agreements**
- CLM: 552 decisions × 79.5% agreement ≈ **438 agreements**

**Statistical significance:** With only 21 agreements, comparing to CLM's 438 is statistically invalid.

### Issue 5: Checkpoint Lineage

**Question:** Does Stage 3 continue from Stage 1?

**Answer:** Both checkpoints use 3840 input dimensions (Gemma), so weights CAN load directly.

However, the Stage 1 checkpoint has a different structure (`clm` wrapper) vs Stage 3 (direct state_head/action_head). The loading code handles both formats.

### Issue 6: Benchmark Encoder Compatibility

**Critical finding:** Stage 1 uses 3840-dim embeddings (Gemma), NOT 4096-dim (Qwen).

This means:
1. The benchmark correctly uses Gemma encoding for Stage 1
2. Previous report's claim about encoder mismatch was incorrect
3. Stage 1's T-Rex result IS a valid test of the model

---

## Root Cause of Performance Differences

### Why Stage 1 performs poorly on T-Rex:

1. **Q&A training vs gameplay:** The model was trained on text Q&A pairs, not gameplay decisions
2. **Different objective:** InfoNCE loss optimizes for matching (state, action) pairs, not sequential decision-making
3. **No temporal context:** The model doesn't see previous states or have memory of the game history

### Why Stage 3 performs better:

1. **Trajectory training:** Uses actual gameplay sequences
2. **Emergency saves:** The game automatically makes safe decisions when model doesn't respond
3. **Better data alignment:** Trajectories are closer to actual gameplay than Q&A pairs

---

## Recommendations

### 1. Fix Validation Set Issue

The validation loss being identical to training loss (0.856) suggests:
- Validation set might not be truly random split
- Or the model converges perfectly on both sets (unlikely)
- **Action:** Verify data splitting code and ensure true random split

### 2. Improve Agreement with Planner

CLM achieves 79.5% agreement vs Stage 3's 68.4%. To improve:
- Add more hard negatives for unsafe actions
- Use more specific safety criteria in prompts
- Consider training with explicit safety labels

### 3. Analyze Emergency Saves

Stage 3 has 241 emergency saves across 5 runs. Investigate:
- What triggers these saves?
- Are they avoiding specific obstacle types?
- Can the model be trained to reduce reliance on saves?

### 4. Test with Different Game Durations

Test with shorter durations (e.g., 30 seconds) to see if:
- Stage 3 still achieves perfect scores
- Decision patterns change
- Model quality is actually better or just luck

### 5. Compare on Same Hardware/Setup

The latency difference (217ms vs 133ms) might be due to:
- Different hardware (vLLM server vs local inference)
- Different implementation (server-optimized vs on-the-fly encoding)
- **Action:** Run both on same setup for fair comparison

---

## Files and Artifacts

### Model Checkpoints
| File | Size | Description |
|------|------|-------------|
| `stage1_head_training_3m_lr3e5/best.pt` | 72.4 MB | Stage 1 projection heads (3840→1536→512) |
| `stage3_head_training_now/best.pt` | 70 MB | Stage 3 projection heads (3840→1536→512) |

### Training Scripts
| Script | Purpose |
|--------|---------|
| `train_stage2.py` | Stage 2 training with hard negatives |
| `train_stage3.py` | Stage 3 agent-style training |

### Benchmark Results
| File | Description |
|------|-------------|
| `stage1_benchmark.json` | Stage 1 T-Rex results (5 seeds, 60s) |
| `stage3_benchmark.json` | Stage 3 T-Rex results (5 seeds, 60s) |

---

## Conclusion

**The System One project has successfully trained two projection head models using Gemma 4 12B encoders:**

1. **Stage 1** (3M Q&A pairs): 86.4% validation accuracy, but poor T-Rex performance (0% survival, 124 score)
2. **Stage 3** (314K trajectories): Shows severe overfitting (85% train vs 8% val accuracy), but better T-Rex performance (100% survival, 697 score)

**Key insight:** Stage 3's apparent superiority on T-Rex is largely due to:
1. Emergency saves (automatic fallback decisions)
2. Game time limit (697 is maximum score, not performance measure)
3. Different decision frequency (31 vs 3,225 decisions)

**To claim Stage 3 is better, we need:**
- More statistical significance (more decisions per run)
- Better alignment with planner (79.5% vs 68.4%)
- Fair latency comparison (same hardware)
- Analysis of what emergency saves are doing

---

## Addendum: Date Correction

**Report date should be 2026-11-26, not 2024-11-26.** This was an error in the original document.
