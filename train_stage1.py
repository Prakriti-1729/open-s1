#!/usr/bin/env python3
"""Stage 1 contrastive training on precomputed (state, answer) vectors from either encoder.

Same recipe as the notebook's Stage 1 (clm.ipynb cells 9/59/63): two ProjectionHeads
(D -> 1536 -> 1536+LayerNorm -> 512), bidirectional InfoNCE with learned logit scale, other pairs
from the same document masked out of the in-batch negatives, batch 8192, grad clip 1.0, AdamW wd 0,
document-level 1% validation split (blake2b(doc_id) % 100 == 0).

Differences from the notebook, on purpose:
  * all vectors are loaded into RAM once and shuffled globally every epoch (the notebook re-read
    every chunk from disk each epoch and shuffled only within groups of 8 chunks);
  * a staged LR schedule ("5:1e-3,3:1e-4,40:3e-5") so a fresh run follows the same lineage;
  * every epoch also scores the Safe-vs-Unsafe label probe from a cached encoding (make_probe_cache.py),
    so label reading is tracked as a curve, not one number at the end;
  * validation top-1 is always within shuffled batches of 1024 (the old history's metric broke at ~epoch 106).

Data formats:
  --format gemma : dirs of chunk_*.pt with state/action [n, 3840] fp16, doc_ids, validation (stage1_cache*)
  --format qwen  : dir(s) of chunk_XXXX_q.npy / _a.npy [n, 4096] fp16 + chunk_XXXX_meta.parquet (doc_id, pair_idx)
                   from Contrastive-LM/CLM-v0.1-Pretrain-Nemotron

    python train_stage1.py --format gemma --data stage1_cache stage1_cache_extra_2m \
        --init stage1_head_training_3m_lr3e5/best.pt --schedule 40:3e-5 --probe probe_cache_gemma.pt \
        --out stage1_gemma_continue
    python train_stage1.py --format qwen --data qwen_pretrain_cache/shard_00 --max-pairs 3000000 \
        --schedule 5:1e-3,3:1e-4,40:3e-5 --probe probe_cache_qwen.pt --out stage1_qwen_3m
"""
import argparse
import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, input_dim, width=1536, output_dim=512):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, width)
        self.hidden_layer = nn.Linear(width, width)
        self.layer_norm = nn.LayerNorm(width)
        self.output_layer = nn.Linear(width, output_dim)

    def forward(self, x):
        x = F.gelu(self.input_layer(x.float()))
        x = F.gelu(self.layer_norm(self.hidden_layer(x)))
        return F.normalize(self.output_layer(x), dim=-1)


class CLMHeads(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.state_head = ProjectionHead(input_dim)
        self.action_head = ProjectionHead(input_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def scale(self):
        return self.logit_scale.exp().clamp(max=100.0)


def is_validation(doc_id):
    digest = hashlib.blake2b(str(doc_id).encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % 100 == 0


LOADED_GEMMA = []  # (chunk path, first global row, rows) of every chunk load_gemma read, in order


def load_gemma(dirs, max_pairs):
    S, A, docs, val = [], [], [], []
    n = 0
    for d in dirs:
        files = sorted(Path(d).glob("chunk_*.pt"))
        assert files, f"no chunks in {d}"
        for f in files:
            c = torch.load(f, map_location="cpu", weights_only=True)
            LOADED_GEMMA.append((f, n, len(c["state"])))
            S.append(c["state"]); A.append(c["action"])
            docs += [str(x) for x in c["doc_ids"]]; val += list(c["validation"])
            n += len(c["state"])
            if max_pairs and n >= max_pairs:
                break
        if max_pairs and n >= max_pairs:
            break
    return torch.cat(S), torch.cat(A), docs, torch.tensor(val, dtype=torch.bool)


LOADED_CHUNKS = []  # (meta path, first global row, rows) of every chunk load_qwen filled, in order


def load_qwen(dirs, max_pairs):
    """Fill preallocated fp16 tensors chunk by chunk (no torch.cat: 10M pairs is already 164 GB)."""
    import pyarrow.parquet as pq
    chunks = []
    for d in dirs:
        for m in sorted(Path(d).glob("chunk_*_meta.parquet")):
            stem = m.name[: -len("_meta.parquet")]
            q, a = Path(d) / f"{stem}_q.npy", Path(d) / f"{stem}_a.npy"
            if q.exists() and a.exists():
                chunks.append((m, q, a))
            else:
                print(f"  skipping {d}/{stem}: vectors not downloaded", flush=True)
    assert chunks, f"no chunks in {dirs}"
    sizes = [np.load(q, mmap_mode="r").shape for _, q, _ in chunks]
    total = sum(n for n, _ in sizes)
    total = min(total, max_pairs) if max_pairs else total
    S = torch.empty(total, sizes[0][1], dtype=torch.float16)
    A = torch.empty_like(S)
    docs, n = [], 0
    LOADED_CHUNKS.clear()
    for m, q, a in chunks:
        if n >= total:
            break
        ids = pq.read_table(m, columns=["doc_id"]).column("doc_id").to_pylist()
        k = min(len(ids), total - n)
        S[n:n + k] = torch.from_numpy(np.load(q, mmap_mode="r")[:k])
        A[n:n + k] = torch.from_numpy(np.load(a, mmap_mode="r")[:k])
        docs += ids[:k]
        LOADED_CHUNKS.append((m, n, k))
        n += k
    val = torch.tensor([is_validation(x) for x in docs], dtype=torch.bool)
    return S, A, docs, val


class HardNegatives:
    """CLM's published Qwen3-8B hard negatives (jackyk02/nemotron_dqa_qwen3_8b_neg_embeddings).

    chunk_YYYY_n.npy [100000, 10, 4096] fp16 (zero rows pad), _ncnt.npy [100000] uint8 valid count,
    row-aligned with the q/a store's chunk_YYYY. Memory-mapped; gathered per batch.
    """

    def __init__(self, root):
        import pyarrow.parquet as pq
        self.parts = []  # (first global row, rows, n memmap, cnt array) for chunks that have negatives
        for meta, start, rows in LOADED_CHUNKS:
            stem = meta.name[: -len("_meta.parquet")]
            n = Path(root) / meta.parent.name / f"{stem}_n.npy"
            if not n.exists():
                continue
            nmeta = pq.read_table(n.with_name(f"{stem}_nmeta.parquet"), columns=["doc_id", "pair_idx"])
            qmeta = pq.read_table(meta, columns=["doc_id", "pair_idx"])
            assert nmeta.slice(0, rows).equals(qmeta.slice(0, rows)), f"negatives not aligned with {meta}"
            cnt = np.load(n.with_name(f"{stem}_ncnt.npy"))
            self.parts.append((start, rows, np.load(n, mmap_mode="r"), cnt))
        assert self.parts, f"no hard negatives under {root} match the loaded chunks"
        self.starts = np.array([p[0] for p in self.parts])
        self.k, self.dim = self.parts[0][2].shape[1:]
        covered = sum(p[1] for p in self.parts)
        valid = sum(int((p[3][:p[1]] > 0).sum()) for p in self.parts)
        print(f"hard negatives: {len(self.parts)} chunks, {covered:,} rows covered, {valid:,} with >=1 negative",
              flush=True)

    def gather(self, idx, parts=16):
        """Read a batch's negatives with `parts` threads: one reader keeps the NVMe queue near-empty
        (~1.2 GB/s, 12 min per 3M-pair epoch); many keep it busy."""
        if parts > 1 and len(idx) >= 2 * parts:
            if not hasattr(self, "pool"):
                self.pool = ThreadPoolExecutor(parts)
            pieces = list(self.pool.map(lambda x: self.gather(x, 1), idx.chunk(parts)))
            return torch.cat([p[0] for p in pieces]), torch.cat([p[1] for p in pieces])
        idx = idx.numpy()
        out = np.zeros((len(idx), self.k, self.dim), np.float16)
        cnt = np.zeros(len(idx), np.uint8)
        part = np.searchsorted(self.starts, idx, side="right") - 1
        for p in np.unique(part):
            if p < 0:
                continue
            start, rows, n, c = self.parts[p]
            sel = np.nonzero(part == p)[0]
            local = idx[sel] - start
            keep = local < rows
            sel, local = sel[keep], local[keep]
            order = np.argsort(local)
            sel, local = sel[order], local[order]
            out[sel] = n[local]
            cnt[sel] = c[local]
        return torch.from_numpy(out), torch.from_numpy(cnt)


class GemmaHardNegatives:
    """Our Gemma 4 12B hard negatives (stage2_cache_aligned): chunk_NNNNNN.pt with 'negative' [rows, 3, 3840]
    fp16 and a prefix-shaped 'negative_mask', one file per stage1_cache chunk of the same name and length.
    Small enough (1M pairs, 23 GB) to hold in RAM; same gather() interface as HardNegatives."""

    def __init__(self, root):
        root = Path(root)
        hits = [(f, start, rows) for f, start, rows in LOADED_GEMMA if (root / f.name).exists()
                and f.parent.name == "stage1_cache"]
        assert hits, f"no hard negatives under {root} match the loaded stage1_cache chunks"
        first = torch.load(root / hits[0][0].name, map_location="cpu", weights_only=True)["negative"]
        self.k, self.dim = first.shape[1:]
        self.total = max(start + rows for _, start, rows in LOADED_GEMMA)
        self.neg = torch.zeros(self.total, self.k, self.dim, dtype=torch.float16)
        self.cnt = torch.zeros(self.total, dtype=torch.uint8)
        for f, start, rows in hits:
            c = torch.load(root / f.name, map_location="cpu", weights_only=True)
            m = c["negative_mask"]
            assert len(m) == rows, f"{f.name}: {len(m)} negative rows vs {rows} pairs"
            assert not (m[:, 1:] & ~m[:, :-1]).any(), f"{f.name}: mask is not prefix-shaped"
            self.neg[start:start + rows] = c["negative"]
            self.cnt[start:start + rows] = m.sum(1).to(torch.uint8)
        print(f"hard negatives (gemma): {len(hits)} chunks, {sum(r for *_, r in hits):,} rows covered, "
              f"{int((self.cnt > 0).sum()):,} with >=1 negative, k={self.k}", flush=True)

    def gather(self, idx, parts=16):
        return self.neg[idx], self.cnt[idx]


def contrastive_hn(clm, s, a, doc, neg, cnt, weight):
    """InfoNCE as `contrastive`, plus each pair's hard negatives appended to the q->a logits.

    A hard negative enters the q->a softmax with an extra log(weight), i.e. counted `weight` times;
    padding (beyond cnt) is masked. The a->q direction is unchanged.
    """
    zs, za = clm.state_head(s), clm.action_head(a)
    b, k, d = neg.shape
    zn = clm.action_head(neg.reshape(b * k, d)).reshape(b, k, -1)
    scale = clm.scale()
    scores = scale * zs @ za.T
    same = doc[:, None] == doc[None, :]
    same.fill_diagonal_(False)
    scores = scores.masked_fill(same, float("-inf"))
    hn = scale * torch.einsum("bd,bkd->bk", zs, zn) + math.log(weight)
    hn = hn.masked_fill(torch.arange(k, device=s.device)[None, :] >= cnt[:, None], float("-inf"))
    target = torch.arange(b, device=s.device)
    loss = 0.5 * (F.cross_entropy(torch.cat([scores, hn], 1), target) + F.cross_entropy(scores.T, target))
    return loss, (scores.argmax(1) == target).sum().item()


def doc_codes(docs):
    table = {}
    return torch.tensor([table.setdefault(d, len(table)) for d in docs], dtype=torch.long)


def contrastive(clm, s, a, doc):
    zs, za = clm.state_head(s), clm.action_head(a)
    scores = clm.scale() * zs @ za.T
    same = doc[:, None] == doc[None, :]
    same.fill_diagonal_(False)
    scores = scores.masked_fill(same, float("-inf"))
    target = torch.arange(len(s), device=s.device)
    loss = 0.5 * (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target))
    return loss, (scores.argmax(1) == target).sum().item()


@torch.no_grad()
def evaluate(clm, S, A, doc, device, batch=1024):
    clm.eval()
    order = torch.randperm(len(S), generator=torch.Generator().manual_seed(123))
    loss_sum, hits, n = 0.0, 0, 0
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        if len(idx) < 2:
            continue
        loss, h = contrastive(clm, S[idx].to(device), A[idx].to(device), doc[idx].to(device))
        loss_sum += loss.item() * len(idx); hits += h; n += len(idx)
    return loss_sum / n, hits / n


@torch.no_grad()
def label_probe(clm, cache, device):
    clm.eval()
    zs = clm.state_head(cache["states"].to(device))
    out = {}
    for name, w in cache["wordings"].items():
        m = ((zs * clm.action_head(w["safe"].to(device))).sum(-1)
             - (zs * clm.action_head(w["unsafe"].to(device))).sum(-1))
        out[name] = round((m > 0).float().mean().item(), 3)
    # the four wordings that state safety in words; "notes only" carries no safety label
    labelled = [k for k in out if k != "notes only"]
    out["mean_labelled"] = round(sum(out[k] for k in labelled) / len(labelled), 3)
    return out


def compact(row):
    """One log line per epoch; the per-pattern replay detail stays in history.json."""
    return json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "patterns"} if k == "replay" else v)
                       for k, v in row.items()})


def parse_schedule(text):
    plan = []
    for part in text.split(","):
        e, lr = part.split(":")
        plan += [float(lr)] * int(e)
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--format", choices=("gemma", "qwen"), required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--init", default=None, help="checkpoint with a 'clm' state dict; omit for fresh heads")
    ap.add_argument("--schedule", default="40:3e-5", help="comma list of epochs:lr")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--probe", default=None, help="probe cache from make_probe_cache.py (same encoder!)")
    ap.add_argument("--hardneg", default=None, help="hard-negative store: qwen_hardneg_cache (qwen) or stage2_cache_aligned (gemma)")
    ap.add_argument("--hard-neg-weight", type=float, default=2.0)
    ap.add_argument("--replay", default=None, help="replay cache from replay_probe.py cache (same encoder!)")
    ap.add_argument("--save-every", type=int, default=0, help="also keep epochNNN.pt every N epochs")
    ap.add_argument("--seed", type=int, default=0, help="head init and shuffle order (runs vary a lot by seed)")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    t0 = time.time()
    S, A, docs, val = (load_gemma if a.format == "gemma" else load_qwen)(a.data, a.max_pairs)
    if a.max_pairs:
        S, A, docs, val = S[:a.max_pairs], A[:a.max_pairs], docs[:a.max_pairs], val[:a.max_pairs]
    doc = doc_codes(docs)
    tr, va = (~val).nonzero().squeeze(1), val.nonzero().squeeze(1)
    Sv, Av, dv = S[va], A[va], doc[va]
    dim = S.shape[1]
    # which frozen encoder (and layer) the vectors came from: gemma, qwen, or gemma_L<layer> (stage1_cache_L<layer>)
    layers = {m.group(1) for d in a.data for m in [re.search(r"_L(\d+)$", str(d).rstrip("/"))] if m}
    assert len(layers) <= 1, f"--data mixes encoder layers: {a.data}"
    encoder = a.format + (f"_L{layers.pop()}" if layers else "")
    print(f"loaded {len(S):,} pairs (train {len(tr):,}, val {len(va):,}), dim {dim}, "
          f"{len(set(docs)):,} docs [{time.time() - t0:.0f}s]", flush=True)

    clm = CLMHeads(dim)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        clm.load_state_dict(ck["clm"] if "clm" in ck else ck)
    clm.to(device)
    probe = torch.load(a.probe, map_location="cpu", weights_only=True) if a.probe else None
    if probe is not None:
        assert probe["states"].shape[1] == dim, "probe cache was made with a different encoder"
        assert probe.get("encoder", encoder) == encoder, f"probe cache is {probe.get('encoder')}, data is {encoder}"

    hardneg = ((GemmaHardNegatives if a.format == "gemma" else HardNegatives)(a.hardneg)
               if a.hardneg else None)
    replay = torch.load(a.replay, map_location="cpu", weights_only=False) if a.replay else None
    if replay is not None:
        assert replay["states"].shape[1] == dim, "replay cache was made with a different encoder"
        assert replay.get("encoder", encoder) == encoder, f"replay cache is {replay.get('encoder')}, data is {encoder}"
        from replay_probe import score as replay_score

    lrs = parse_schedule(a.schedule)
    opt = torch.optim.AdamW(clm.parameters(), lr=lrs[0], weight_decay=0.0)
    history = {"config": vars(a), "encoder": encoder, "pairs": len(S), "epochs": []}
    vl, vt = evaluate(clm, Sv, Av, dv, device)
    row = {"epoch": 0, "val_loss": vl, "val_top1_1024": vt}
    if probe is not None:
        row["probe"] = label_probe(clm, probe, device)
    if replay is not None:
        row["replay"] = replay_score(clm.state_head, clm.action_head, replay, device)
    history["epochs"].append(row)
    print(compact(row), flush=True)
    best = vl
    best_replay = (-1.0, -1.0)  # (safe_macro, agree_macro); selection on the replay probe, the game is the test

    for epoch, lr in enumerate(lrs, start=1):
        for g in opt.param_groups:
            g["lr"] = lr
        clm.train()
        te = time.time()
        perm = tr[torch.randperm(len(tr))]
        loss_sum, n = 0.0, 0
        batches = [perm[i:i + a.batch_size] for i in range(0, len(perm), a.batch_size)]
        batches = [b for b in batches if len(b) >= 2]
        pool = ThreadPoolExecutor(2) if hardneg else None
        ahead = [pool.submit(hardneg.gather, b) for b in batches[:2]] if hardneg else []
        for bi, idx in enumerate(batches):
            s = S[idx].to(device, non_blocking=True)
            x = A[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if hardneg:
                neg, cnt = ahead.pop(0).result()
                if bi + 2 < len(batches):
                    ahead.append(pool.submit(hardneg.gather, batches[bi + 2]))
                loss, _ = contrastive_hn(clm, s, x, doc[idx].to(device), neg.to(device), cnt.to(device).long(),
                                         a.hard_neg_weight)
            else:
                loss, _ = contrastive(clm, s, x, doc[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clm.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * len(idx); n += len(idx)
        if pool:
            pool.shutdown()
        vl, vt = evaluate(clm, Sv, Av, dv, device)
        row = {"epoch": epoch, "lr": lr, "train_loss": loss_sum / n, "val_loss": vl, "val_top1_1024": vt,
               "seconds": round(time.time() - te, 1)}
        if probe is not None:
            row["probe"] = label_probe(clm, probe, device)
        if replay is not None:
            row["replay"] = replay_score(clm.state_head, clm.action_head, replay, device)
            clm.train()
        history["epochs"].append(row)
        print(compact(row), flush=True)
        payload = {"clm": clm.state_dict(), "encoder": encoder, "epoch": epoch, "validation_loss": vl, "validation_top1_1024": vt,
                   "encoder": a.format, "input_dim": dim, "pairs": len(S), "init": a.init,
                   "hardneg": a.hardneg}
        torch.save(payload, out / "latest.pt")
        if vl < best:
            best = vl
            torch.save(payload, out / "best.pt")
        if replay is not None:
            key = (row["replay"]["safe_macro"], row["replay"]["agree_macro"])
            if key > best_replay:
                best_replay = key
                torch.save({**payload, "replay": row["replay"]}, out / "best_replay.pt")
        if (epoch in (1, 3, 5, 8, 10, 20, 30, 40, 64, 100) or epoch == len(lrs) or len(lrs) <= 30
                or (a.save_every and epoch % a.save_every == 0)):
            torch.save(payload, out / f"epoch{epoch:03d}.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
