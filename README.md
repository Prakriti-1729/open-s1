# open-s1

[![tests](https://dl.circleci.com/status-badge/img/gh/Prakriti-1729/open-s1/tree/main.svg?style=shield)](https://dl.circleci.com/status-badge/redirect/gh/Prakriti-1729/open-s1/tree/main)

**An open rebuild of a "System 1" choice model on Gemma 4 12B, with the evaluation tooling to check where it
matches the original and where it doesn't.**

A System 1 model makes fast, single-pass decisions. Given a situation and a list of options, it scores every option in
one forward pass of a frozen LLM encoder plus two small trained heads, with no generation. I rebuilt this design,
popularized by Contrastive-LM's CLM-v0.1-8B, on Google's Gemma 4 12B. I trained and scored about 170 checkpoints and built a
benchmark harness and scorecard to compare them with CLM honestly.

> open-s1 is an independent project. It is not affiliated with or endorsed by Contrastive-LM. "CLM" refers to their
> published CLM-v0.1-8B model, which this project uses as its baseline.

**Full write-up: [REPORT.md](REPORT.md)**

## Results at a glance

Held-out test split, scored as the fraction of CLM's improvement over chance (1.00 = CLM, 0 = chance):

| System | Composite | T-Rex deaths ↓ | Banking77 % | BFCL % | Q&A recall@1 % |
|---|---|---|---|---|---|
| CLM-v0.1-8B (baseline, ~20× the training data) | 1.00 | 22 | 13.5 | 80.4 | 68.0 |
| **open-s1, Gemma 4 12B, 3M pairs + hard negatives** | **0.73** | 41 | 9.1 | 70.9 | **69.9** |
| open-s1, Gemma 4 12B layer 36 (T-Rex specialist) | 0.32 | **0** | 1.7 | 40.1 | 8.5 |
| Chance | 0 | 60 | 1.3 | 34.5 | 0.05 |

- The general Gemma model **matches CLM on held-out retrieval** and gets about **three quarters of CLM's lift
  overall**, using 1/20 of its data.
- A layer-36 variant **never dies in the T-Rex game where CLM dies 22 times**, but it is near chance on everything else.
  That trade-off is one of the main findings.

## Key findings

1. **The benchmark first had to be fixed.** With the game's safety shield on, even a policy that never jumps survives
   every run, so the original headline numbers were artifacts. All results here are with the shield off.
2. **The failure was a decision error: the models read the Safe/Unsafe labels backwards.** Every crash follows an option
   the planner labelled Unsafe, and changing the prompt wording doesn't fix it.
3. **Label reading comes from repeated passes, not more data.** With the training budget fixed, 1M–3M pairs beat CLM in
   5 of 8 runs, and 6M–10M pairs in 0 of 6. More data lowers validation loss but doesn't teach the skill.
   ![test deaths vs unique pairs](official_benchmark/figures/data_vs_passes.png)
4. **The encoder layer matters more than the training tricks.** Gemma's last layer never learned label reading. Layer 36
   of 48 did, on the same data and with the same heads.
5. **Hard negatives sharpen a skill but don't create it**, and **validation loss picks the wrong checkpoints.**
   Selection therefore uses game play on validation seeds plus a dev/test-split scorecard.

## What I built

- **Training pipeline** (`train_stage1.py`, `train_stage2.py`, `train_stage3.py`)
  - InfoNCE training of the projection heads with same-document masking.
  - Memory-mapped loading of 10M pairs (164 GB) and hard negatives read with 16 threads (4.4 min per epoch instead of 14).
  - Evaluation of the replay probe at every epoch.
- **Layer-wise encoding** (`encode_layers.py`, `encode_l36_3m.py`, `scripts/encode_l36_ctl.sh`)
  - Takes the residual stream at any Gemma layer.
  - Checked against the stored vectors: cosine similarity 0.9996.
  - A pausable, resumable multi-GPU encoding job with a GPU-hours ledger (22.3 GPU-hours for 3M pairs).
- **Benchmark harness** (`official_benchmark/benchmark_honest.py`, `game_sweep.py`)
  - Builds requests the same way as CLM's server, so the comparison is like for like.
  - Lockstep and real-time modes.
  - A text-keyed vector cache that cuts a 5-seed evaluation to ~8 CPU-minutes, giving identical results.
  - Parallel checkpoint sweeps.
- **Replay probe** (`official_benchmark/collect_replay.py`, `replay_probe.py`): 2,074 real game decisions scored by
  danger pattern in under a second per checkpoint.
- **Zero-shot suite and scorecard** (`zeroshot/`)
  - Banking77, BFCL, held-out Q&A retrieval and SWE-bench best-of-N.
  - Reproduces CLM's published numbers (Banking77 13.47% vs 13.4%).
  - One composite metric, chosen on dev and reported on test.
- **Failure analysis** (`official_benchmark/analyze_crashes.py`, `probe_labels.py`) and a **replay viewer**
  (`demo/trex/`) that plays three models side by side on the same course, decision by decision.
- **Bugs found and fixed** in the original pipeline: heads loaded with the wrong weights, an accuracy metric that was
  always ~5%, misaligned hard negatives, and a train/validation comparison that wasn't like for like (REPORT §12).

## Repository layout

```
REPORT.md                  findings, organized by topic (start here)
train_stage{1,2,3}.py      head training
encode_layers.py, encode_l36_3m.py, make_probe_cache.py, replay_probe.py
scripts/                   the exact run scripts behind each experiment
official_benchmark/        T-Rex harness, sweeps, probes, crash analysis
  results/                 every benchmark result (JSON + logs) and the experiment logs (01_ to 05_*.md)
zeroshot/                  zero-shot suite, scorecard, SCORECARD_{dev,test}.md
runs/                      training curves (history.json) of every run
tests/                     unit tests (CPU only, no models needed), run in CI (CircleCI) on every push
demo/trex/                 side-by-side replay viewer (open index.html via a local web server)
terminal-demo/             small next-command demo for the agent-trajectory model
logs/                      raw training and encoding logs
archive/                   earlier reports, kept for history (they contain claims later found wrong)
```

## Reproducing

Model checkpoints and embedding caches (hundreds of GB) are not included. The code expects:

- **Python 3.12** and `pip install -r requirements.txt` (install the PyTorch build that matches your CUDA first). The run
  scripts use `$PYTHON` (default `python`).
- **Encoders in the local Hugging Face cache** at the revisions pinned in `official_benchmark/hub.py` and
  `official_benchmark/qwen_reference.json`: `google/gemma-4-12B`, `Qwen/Qwen3-8B`, and CLM's heads
  `Contrastive-LM/CLM-v0.1-8B`. Set `GEMMA_PATH` to use a local copy of Gemma.
- **The T-Rex harness and CLM client** from Contrastive-LM's CLM release, placed at `official_benchmark/clm_reference/`
  (`examples/t_rex` and `src/clm`). Its heads module goes at `official_benchmark/official_qwen_heads.py`. These are
  third-party code, so they aren't redistributed here. The game engine itself comes from
  [laya-vs-jev](https://github.com/virajbhartiya/laya-vs-jev) (Apache-2.0).
- **Data:** Nemotron-CC HQA pairs and CLM's published Qwen embeddings (`Contrastive-LM/CLM-v0.1-Pretrain-Nemotron`)
  from the Hugging Face Hub. The held-out Q&A file `final_qa_test_text.json` (Nemotron-CC text, 5,000 documents from document 125,011,
  seed 20261114, used to keep test documents out of training) is not redistributed. The zero-shot datasets are listed in
  `zeroshot/RESULTS.md`.

Examples:

```bash
# train heads on 3M Gemma pairs, scoring the replay probe every epoch
python train_stage1.py --format gemma --data stage1_cache stage1_cache_extra_2m --max-pairs 3000000 \
    --replay replay_cache_gemma.pt --out stage1_gemma_3m_s0

# play a set of checkpoints on validation seeds 100-104 (lockstep, shield off, cached vectors)
cd official_benchmark && python game_sweep.py --help

# rebuild the dev scorecard for every swept checkpoint (rows are cached in zeroshot/results/scorecard/)
cd zeroshot && python scorecard.py dev --swept
```

## Tests

```bash
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
pytest
```

The tests cover the head architecture, the InfoNCE losses (same-document masking, hard-negative weighting and padding), the
validation split, the scorecard's normalisation and clipping, and the pinned model-path resolution. They run on CPU in
seconds, with no models or data, and CircleCI runs them on every push (`.circleci/config.yml`; an equivalent GitHub Actions workflow is in
`.github/workflows/tests.yml`).

## License

The code in this repository is MIT-licensed (see [LICENSE](LICENSE)). Third-party models, data and code keep their own
licenses.
