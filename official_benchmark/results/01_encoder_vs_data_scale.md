# Experiment 1: encoder vs data scale (2026-11-27)

Question: at our data size (3M Nemotron Q&A pairs), is the label-reading failure caused by the Gemma 4 12B encoder or by
too little data?

Setup: one trainer (`train_stage1.py`) and one recipe for both encoders (InfoNCE, same-document masking, batch 8192,
AdamW, global shuffle, 1% document-level validation).
- **Gemma:** continued from `stage1_head_training_3m_lr3e5/best.pt` for 40 epochs at 3e-5 → `stage1_gemma_continue/`.
- **Qwen3-8B:** fresh heads on 3M pairs of CLM's published embeddings (`Contrastive-LM/CLM-v0.1-Pretrain-Nemotron`,
  shard_00 chunks 0–29), schedule 5@1e-3, 3@1e-4, 40@3e-5 (the Gemma lineage) → `stage1_qwen_3m/`.
- **Label probe:** every epoch, from cached encodings (`make_probe_cache.py`). T-Rex in lockstep 6, shield off,
  5 seeds (both GPUs were shared with another user's jobs, so real-time runs would be contaminated).

## 1. Training longer on the same Gemma data does nothing

Best validation loss is at epoch 1 (0.848 → 0.719; the global shuffle alone does that). It then rises steadily
(0.819 at epoch 40). The probe stays flat at 32–40% (mean of labelled wordings). Gemma at 3M pairs is saturated.

## 2. With the same data and recipe, Qwen learns what the probe measures and Gemma doesn't

| Probe (safe text wins) | Qwen heads 3M (ep 48) | Gemma heads 3M (~200 ep) | CLM (60M + mid + post) |
|---|---|---|---|
| harness wording | **100%** | 39% | 100% |
| "Safe." vs "Unsafe." | **100%** | 0% | 100% |
| guided wording | **96%** | 22% | 100% |
| plain English | 44% | 30% | 100% |
| mean of labelled wordings | **88%** | 38% | 100% |

The raw encoder vectors (no heads) prefer neither text (harness wording: Gemma 11%, Qwen 22%). The skill is learned
from the Q&A data, and it's learnable on Qwen's representation but not on Gemma's last-layer vector.
(Qwen's epoch-0 100% comes from randomly initialised heads and means nothing.)

## 3. ...but the probe covers only one of the game's situations, and T-Rex doesn't improve

| Lockstep, shield off | Deaths | Agreement | Picks Unsafe when it matters |
|---|---|---|---|
| CLM-v0.1-8B | 22 | 88% | 7% |
| Qwen heads 3M | 60 | 7% | 79% |
| Gemma Stage 1 | 60 | 61% | 88% |

By situation (top choice = planner's Best / = an Unsafe option):

| Situation | CLM | Qwen heads 3M | Gemma Stage 1 |
|---|---|---|---|
| ground, some options Unsafe (what the probe tests) | 100% / 4% | **81% / 19%** | 12% / 88% |
| ground, all safe, one "Best" | 100% / 0% | 8% / 0% | 44% / 0% |
| airborne ("Keeps flying" / "Drops onto the X") | — / 3% | — / **72%** | — / 0% |

Qwen heads do transfer the Safe-vs-Unsafe skill to the game on the ground. They die in the air by choosing
"Unsafe. Drops onto the X. Collision.", and they ignore "Best" among safe options. CLM handles every situation.

## Conclusions

1. **The encoder matters.** At 3M pairs, Qwen's representation supports learning label-reading and Gemma's last
   layer doesn't (ground Safe/Unsafe: 81% vs 12%).
2. **3M pairs isn't enough on either encoder** for the whole task. CLM's extra scale (60M pairs, 30M hard negatives,
   1M trajectories) is what covers the airborne and "Best" situations.
3. **The 54-state probe is too narrow to judge checkpoints.** It must cover all four situation types, built from real
   planner states, before it can stand in for the game.

## Next

- Replace the probe with a **replay probe**: real planner states (`data/planner_data.pkl`, 180K snapshots) put
  through `build_question`, stratified by situation, scored offline per situation. Seconds per checkpoint.
- **Scale curve on Qwen with free published embeddings:** 3M → 10M → 30M pairs (shard_00 has ~33M; ~17 min download
  per 3M). Training needs memory-mapped loading past ~20M pairs.
- Then mid-training with CLM's published Qwen hard negatives (`jackyk02/nemotron_dqa_qwen3_8b_neg_embeddings`).
- Gemma: one cheap layer test (middle / ¾ layers, ~200K pairs) to see whether a different layer fixes it. Otherwise
  report it as the encoder ablation.
