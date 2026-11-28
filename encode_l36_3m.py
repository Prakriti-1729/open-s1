#!/usr/bin/env python3
"""Encode the full 3M Stage 1 pairs with Gemma 4 12B at decoder layer 36, with document-prefix sharing.

Rows align 1:1 with the last-layer caches (checked per chunk on doc_ids, and pair_idx for the extra 2M):
  stage1_cache/chunk_k          -> stage1_cache_L36/chunk_k           (k = 0..488; 0..97 already exist)
  stage1_cache_extra_2m/chunk_k -> stage1_cache_extra_2m_L36/chunk_k  (k = 0..976)

Speed-up: each document carries ~8 questions, and every state is "Document:\\n{context}\\n\\nQuestion: {q}".
Causal attention means the hidden state at the last token of a question depends on the shared document tokens
exactly as if they were recomputed, so the document is run once with a KV cache and only the question tokens
are run per pair (cache repeated across the document's questions, explicit positions). States longer than 2048
tokens (left-truncated, so no shared prefix) and single-question documents take the plain path. Answers (<=128
tokens) always take the plain path. `--verify` compares against the plain path on existing L36 chunk 0.

    python -I encode_l36_3m.py --verify --device cuda:1
    python -I encode_l36_3m.py --shard 0/2 --device cuda:0
"""
import argparse
import hashlib
import json
import os
import sys
import time
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from encode_layers import LayerTap, _Stop, encode, stream_pairs  # noqa: E402
from make_probe_cache import load  # noqa: E402
from train_stage1 import is_validation  # noqa: E402

LAYER, CHUNK, MAXLEN = 36, 2048, 2048


def extra_records():
    """stage1_cache_extra_2m order (clm.ipynb cell 55): docs from start_doc, skip base + test docs, pairs in order."""
    from datasets import load_dataset
    run = json.loads((ROOT / "stage1_cache_extra_2m/run.json").read_text())
    excluded = {str(r["doc_id"]) for r in json.loads((ROOT / "final_qa_test_text.json").read_text())["pairs"]}
    for p in sorted((ROOT / "stage1_cache").glob("chunk_*.pt")):
        excluded.update(map(str, torch.load(p, map_location="cpu", weights_only=True, mmap=True)["doc_ids"]))
    stream = load_dataset(run["source"], revision=run["revision"], split="train", streaming=True)
    for row in stream.skip(run["start_doc"]):
        doc_id = str(row["doc_id"])
        if doc_id in excluded:
            continue
        for qa in row["qa_pairs"]:
            q, a = (qa.get("question") or "").strip(), (qa.get("answer") or "").strip()
            if q and a:
                yield doc_id, f"Document:\n{row['context']}\n\nQuestion: {q}", a, int(qa["pair_idx"])


@torch.inference_mode()
def encode_states(tok, model, tap, texts, doc_ids, device):
    """[N, D] fp16 layer-LAYER last-token vectors of left-truncated states, sharing each document's prefix."""
    tok.truncation_side = "left"
    full = tok(texts)["input_ids"]
    out = torch.empty(len(texts), model.config.text_config.hidden_size, dtype=torch.float16)
    plain = []
    i = 0
    while i < len(texts):
        j = i
        while j < len(texts) and doc_ids[j] == doc_ids[i]:
            j += 1
        group = [k for k in range(i, j) if len(full[k]) <= MAXLEN]
        plain += [k for k in range(i, j) if len(full[k]) > MAXLEN]
        if len(group) < 2:
            plain += group
        else:
            seqs = [full[k] for k in group]
            p = 0
            while all(len(s) > p + 1 for s in seqs) and len({s[p] for s in seqs}) == 1:
                p += 1  # common prefix, leaving >= 1 suffix token per row
            from transformers import DynamicCache
            cache = DynamicCache()
            pre = torch.tensor([seqs[0][:p]], device=device)
            try:
                model(input_ids=pre, attention_mask=torch.ones_like(pre), past_key_values=cache, use_cache=True)
            except _Stop:
                pass
            m = len(seqs)
            cache.batch_repeat_interleave(m)
            suf = [s[p:] for s in seqs]
            L = max(map(len, suf))
            ids = torch.full((m, L), tok.pad_token_id, device=device)
            mask = torch.zeros((m, p + L), dtype=torch.long, device=device)
            mask[:, :p] = 1
            for r, s in enumerate(suf):
                ids[r, :len(s)] = torch.tensor(s, device=device)
                mask[r, p:p + len(s)] = 1
            pos = torch.arange(p, p + L, device=device)
            tap.got = {}
            try:
                model(input_ids=ids, attention_mask=mask, position_ids=pos[None].expand(m, -1),
                      cache_position=pos, past_key_values=cache, use_cache=True)
            except _Stop:
                pass
            h = tap.got[LAYER]
            last = torch.tensor([len(s) - 1 for s in suf], device=device)
            v = F.normalize(h[torch.arange(m, device=device), last].float(), dim=-1).half().cpu()
            out[torch.tensor(group)] = v
            del cache
        i = j
    if plain:
        v = encode(tok, model, tap, [texts[k] for k in plain], MAXLEN, "left", device)[LAYER]
        out[torch.tensor(plain)] = v
    return out


def encode_actions(tok, model, tap, texts, device):
    return encode(tok, model, tap, texts, 128, "right", device)[LAYER]


def jobs():
    """(source dir, out dir, chunk index, reference path, record iterator factory)."""
    yield "stage1_cache", ROOT / "stage1_cache_L36", 489, lambda: ((d, s, a, None) for d, s, a in stream_pairs(1_000_000))
    yield "stage1_cache_extra_2m", ROOT / "stage1_cache_extra_2m_L36", 977, extra_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    tok, model = load("gemma", a.device)
    tap = LayerTap(model, [LAYER])

    if a.verify:
        recs = list(islice(stream_pairs(CHUNK), 256))
        ref = torch.load(ROOT / "stage1_cache_L36/chunk_000000.pt", weights_only=True)
        t0 = time.time()
        s = encode_states(tok, model, tap, [r[1] for r in recs], [r[0] for r in recs], a.device)
        torch.cuda.synchronize(); t1 = time.time()
        s_plain = encode(tok, model, tap, [r[1] for r in recs], MAXLEN, "left", a.device)[LAYER]
        torch.cuda.synchronize(); t2 = time.time()
        for name, got in (("prefix-shared", s), ("plain (this run)", s_plain)):
            cos = F.cosine_similarity(got.float(), ref["state"][:256].float(), dim=-1)
            print(f"{name}: cosine to stored L36 states min {cos.min():.5f} mean {cos.mean():.5f}")
        print(f"time: prefix-shared {t1 - t0:.1f}s, plain {t2 - t1:.1f}s for 256 states")
        return

    shard, nshards = map(int, a.shard.split("/"))
    t0, done = time.time(), 0
    for src, dst, n, records in jobs():
        dst.mkdir(exist_ok=True)
        todo = [k for k in range(n) if k % nshards == shard and not (dst / f"chunk_{k:06d}.pt").exists()]
        if not todo:
            continue
        it = records()
        for k in range(n):
            ref = torch.load(ROOT / src / f"chunk_{k:06d}.pt", map_location="cpu", weights_only=True, mmap=True)
            rows = list(islice(it, len(ref["doc_ids"])))
            if k not in todo:
                continue
            assert [r[0] for r in rows] == list(map(str, ref["doc_ids"])), f"{src} chunk {k}: doc_ids differ"
            if "pair_idx" in ref:
                assert [r[3] for r in rows] == list(ref["pair_idx"]), f"{src} chunk {k}: pair_idx differ"
            doc_ids = [r[0] for r in rows]
            s = encode_states(tok, model, tap, [r[1] for r in rows], doc_ids, a.device)
            x = encode_actions(tok, model, tap, [r[2] for r in rows], a.device)
            assert torch.isfinite(s).all() and torch.isfinite(x).all()
            item = {"state": s, "action": x, "doc_ids": doc_ids, "validation": list(ref["validation"]), "layer": LAYER}
            if "pair_idx" in ref:
                item["pair_idx"] = list(ref["pair_idx"])
            tmp = dst / f"chunk_{k:06d}.pt.tmp"
            torch.save(item, tmp)
            os.replace(tmp, dst / f"chunk_{k:06d}.pt")
            done += 1
            el = time.time() - t0
            print(f"{src} chunk {k} done [{el:.0f}s, {el / done:.0f}s/chunk]", flush=True)


if __name__ == "__main__":
    main()
