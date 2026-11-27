#!/usr/bin/env python3
"""Re-encode the first Stage 1 Q&A pairs with Gemma 4 12B at intermediate layers.

Same pairs, order, texts, truncation and pooling as stage1_cache (clm.ipynb cell 8): the
jackyk02/Nemotron-CC-2.1-HQA-Doc-Negatives stream, each document's pairs popped last-first,
state = "Document:\\n{context}\\n\\nQuestion: {q}" (left-truncated to 2048 tokens), action = answer
(right-truncated to 128), last real token, L2-normalised, 2048 pairs per chunk. The only change:
the vector is the residual stream after decoder layer L (1-based) instead of the final output, and
the forward pass stops after the deepest requested layer.

Writes stage1_cache_L{L}/chunk_NNNNNN.pt with the stage1_cache keys, so `train_stage1.py --format
gemma --data stage1_cache_L24` works unchanged. Row i of chunk k matches row i of stage1_cache's chunk k.

    python encode_layers.py --chunks 98 --layers 24 36 --shard 0/2 --device cuda:0
    python encode_layers.py --verify --device cuda:0     # last layer vs stored stage1_cache vectors
"""
import argparse
import os
import time
from pathlib import Path

import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with python -I (it reads streamed data)
from make_probe_cache import load  # noqa: E402
from train_stage1 import is_validation  # noqa: E402

ROOT = Path(__file__).resolve().parent
CHUNK = 2048


def stream_pairs(n):
    from datasets import load_dataset
    ds = load_dataset("jackyk02/Nemotron-CC-2.1-HQA-Doc-Negatives", split="train", streaming=True)
    rows, pending, out = iter(ds), [], 0
    while out < n:
        if pending:
            out += 1
            yield pending.pop()
            continue
        row = next(rows)
        for qa in row["qa_pairs"]:
            q, a = qa["question"].strip(), qa["answer"].strip()
            if q and a:
                pending.append((row["doc_id"], f"Document:\n{row['context']}\n\nQuestion: {q}", a))


class _Stop(Exception):
    pass


class LayerTap:
    """Capture the residual stream after the given 1-based decoder layers; stop after the deepest."""

    def __init__(self, model, layers, stop=True):
        self.layers, self.got = sorted(layers), {}
        blocks = model.language_model.layers
        for L in self.layers:
            blocks[L - 1].register_forward_hook(self._hook(L, stop and L == self.layers[-1]))

    def _hook(self, L, stop):
        def fn(module, args, output):
            self.got[L] = output[0] if isinstance(output, tuple) else output
            if stop:
                raise _Stop
        return fn


@torch.inference_mode()
def encode(tok, model, tap, texts, max_length, side, device, tokens_per_batch=16384):
    """{layer: [N, D] fp16}, plus 'last' (final output) when the tap does not stop the pass."""
    tok.truncation_side = side
    ids = tok(texts, truncation=True, max_length=max_length)["input_ids"]
    order = sorted(range(len(texts)), key=lambda i: len(ids[i]), reverse=True)
    out = {}
    i = 0
    while i < len(order):
        b = max(1, tokens_per_batch // len(ids[order[i]]))
        part = order[i:i + b]
        i += b
        t = tok.pad({"input_ids": [ids[j] for j in part]}, return_tensors="pt").to(device)
        tap.got = {}
        try:
            res = model(**t, use_cache=False)
            tap.got["last"] = res.last_hidden_state
        except _Stop:
            pass
        last = t["attention_mask"].sum(1) - 1
        rows = torch.arange(len(part), device=device)
        for L, h in tap.got.items():
            v = F.normalize(h[rows, last].float(), dim=-1).half().cpu()
            out.setdefault(L, torch.empty(len(texts), v.shape[1], dtype=torch.float16))[torch.tensor(part)] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=98, help="first N stage1_cache chunks (98 = 200,704 pairs)")
    ap.add_argument("--layers", type=int, nargs="+", default=[24, 36])
    ap.add_argument("--shard", default="0/1", help="i/n: this process does chunks k with k %% n == i")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--verify", action="store_true", help="encode chunk 0's first 64 pairs at the last layer")
    a = ap.parse_args()
    tok, model = load("gemma", a.device)

    if a.verify:
        tap = LayerTap(model, [48], stop=False)
        pairs = list(stream_pairs(64))
        ref = torch.load(ROOT / "stage1_cache/chunk_000000.pt", weights_only=True)
        s = encode(tok, model, tap, [p[1] for p in pairs], 2048, "left", a.device)
        x = encode(tok, model, tap, [p[2] for p in pairs], 128, "right", a.device)
        for name, got, want in (("state", s, ref["state"][:64]), ("action", x, ref["action"][:64])):
            cos = F.cosine_similarity(got["last"].float(), want.float(), dim=-1)
            print(f"{name}: cosine to stored vectors min {cos.min():.4f} mean {cos.mean():.4f}")
        print("validation flags match:", [is_validation(p[0]) for p in pairs] == list(ref["validation"][:64]))
        return

    shard, nshards = map(int, a.shard.split("/"))
    dirs = {L: ROOT / f"stage1_cache_L{L}" for L in a.layers}
    for d in dirs.values():
        d.mkdir(exist_ok=True)
    tap = LayerTap(model, a.layers)
    it = stream_pairs(a.chunks * CHUNK)
    t0 = time.time()
    for k in range(a.chunks):
        records = [next(it) for _ in range(CHUNK)]
        name = f"chunk_{k:06d}.pt"
        if k % nshards != shard or all((d / name).exists() for d in dirs.values()):
            continue
        s = encode(tok, model, tap, [r[1] for r in records], 2048, "left", a.device)
        x = encode(tok, model, tap, [r[2] for r in records], 128, "right", a.device)
        doc_ids = [r[0] for r in records]
        for L, d in dirs.items():
            tmp = d / f"{name}.tmp"
            torch.save({"state": s[L], "action": x[L], "doc_ids": doc_ids,
                        "validation": [is_validation(i) for i in doc_ids], "layer": L}, tmp)
            os.replace(tmp, d / name)
        print(f"chunk {k} done [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
