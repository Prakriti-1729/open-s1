# Backups

## 2026-11-27, `day2-freeze` (before the Gemma Day-2-recipe runs)

- Full copy: `/home/praks/work/system-one-backups/2026-11-27-day2/project/` (94 GB, 4,405 files)
- Checksums: `/home/praks/work/system-one-backups/2026-11-27-day2/SHA256SUMS`
  (verify: `cd .../project && sha256sum -c ../SHA256SUMS`)
- Contents: everything in this directory, including all Gemma vector caches (`stage1_cache`,
  `stage1_cache_extra_2m`, `stage2_cache_aligned`, `stage3_agent_cache*`), every head checkpoint,
  notebooks, vector caches and game traces.
- Not copied (re-downloadable from Hugging Face):
  - `qwen_pretrain_cache/` (154 GB): `Contrastive-LM/CLM-v0.1-Pretrain-Nemotron`, shard_00 + shard_01 chunks 0-39
  - `qwen_hardneg_cache/` (233 GB): `jackyk02/nemotron_dqa_qwen3_8b_neg_embeddings`, shard_00 chunks 0-29
- Same disk as the project: protects against overwrites and deletions, not disk failure.
- Git: code, reports and results are committed and tagged `day2-freeze`. Data, checkpoints (`*.pt`) and
  notebooks (they contain proxy settings) are git-ignored; they live in the backup copy.
