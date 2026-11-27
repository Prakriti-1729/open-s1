#!/usr/bin/env python3
"""Stage 2 training for System One: Stage 1 heads + Gemini hard negatives.

Fixes over the previous version of this script:
  * Both heads are loaded from the checkpoint (before, the action weights were
    copied into the state head too).
  * Accuracy = positive answer beats its own hard negatives (before it compared
    argmax to column 0 for every row of an in-batch matrix).
  * Defaults to stage2_cache_aligned (stage2_cache has the negatives reversed
    within each document, so they belong to other questions).
  * Train/validation split uses the per-row `validation` flag from Stage 1, so
    no Stage 1 validation question is ever trained on.
  * Epochs count from 0 for this run (before, resuming from a Stage 1 epoch
    number decided how many Stage 2 epochs ran).
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, input_dim, width, output_dim):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, width)
        self.hidden_layer = nn.Linear(width, width)
        self.layer_norm = nn.LayerNorm(width)
        self.output_layer = nn.Linear(width, output_dim)

    def forward(self, x):
        x = F.gelu(self.input_layer(x.float()))
        x = F.gelu(self.layer_norm(self.hidden_layer(x)))
        return F.normalize(self.output_layer(x), dim=-1)


class GemmaCLMHeads(nn.Module):
    def __init__(self, input_dim=3840, width=1536, output_dim=512):
        super().__init__()
        self.state_head = ProjectionHead(input_dim, width, output_dim)
        self.action_head = ProjectionHead(input_dim, width, output_dim)
        self.logit_scale = nn.Parameter(torch.tensor(3.1857))

    def scale(self):
        return self.logit_scale.exp().clamp(max=100.0)


def load_heads(checkpoint_path):
    """Load a checkpoint in either layout: {"clm": state_dict} or {"state_head", "action_head", "logit_scale"}."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    clm = GemmaCLMHeads()
    if "clm" in ckpt:
        clm.load_state_dict(ckpt["clm"])
    elif "state_head" in ckpt:
        clm.state_head.load_state_dict(ckpt["state_head"])
        clm.action_head.load_state_dict(ckpt["action_head"])
        clm.logit_scale.data = torch.as_tensor(ckpt["logit_scale"]).detach().float()
    else:
        raise KeyError(f"Unknown checkpoint format. Keys: {list(ckpt)}")
    return clm, ckpt.get("epoch", 0)


def load_group(stage1_dir, stage2_dir, names, validation):
    states, actions, negatives, masks, doc_ids = [], [], [], [], []
    for name in names:
        base = torch.load(stage1_dir / name, map_location="cpu", weights_only=True)
        extra = torch.load(stage2_dir / name, map_location="cpu", weights_only=True)
        assert len(base["state"]) == len(extra["negative"]), name
        keep = torch.as_tensor(base["validation"], dtype=torch.bool)
        keep = keep if validation else ~keep
        if not keep.any():
            continue
        states.append(base["state"][keep])
        actions.append(base["action"][keep])
        negatives.append(extra["negative"][keep])
        masks.append(extra["negative_mask"][keep])
        doc_ids.extend(d for d, k in zip(base["doc_ids"], keep.tolist()) if k)
    if not states:
        return None
    return torch.cat(states), torch.cat(actions), torch.cat(negatives), torch.cat(masks), doc_ids


def doc_index(doc_ids, device):
    """Map doc id strings to integers so the same-document mask is one tensor op."""
    table = {}
    return torch.tensor([table.setdefault(str(d), len(table)) for d in doc_ids], device=device)


def embed(clm, s, a, n):
    b, k, w = n.shape
    se = clm.state_head(s)
    ae = clm.action_head(a)
    ne = clm.action_head(n.reshape(b * k, w)).reshape(b, k, -1)
    return se, ae, ne


def training_loss(clm, s, a, n, m, doc):
    se, ae, ne = embed(clm, s, a, n)
    scale = clm.scale()
    b = len(s)
    eye = torch.eye(b, dtype=torch.bool, device=s.device)
    same_doc = (doc[:, None] == doc[None, :]) & ~eye
    in_batch = (scale * se @ ae.T).masked_fill(same_doc, -torch.inf)
    hard = (scale * (se[:, None, :] * ne).sum(-1)).masked_fill(~m, -torch.inf)
    targets = torch.arange(b, device=s.device)
    s2a = F.cross_entropy(torch.cat([in_batch, hard], dim=1), targets)
    a2s = F.cross_entropy(in_batch.T, targets)
    return 0.5 * (s2a + a2s)


@torch.no_grad()
def evaluate(clm, stage1_dir, stage2_dir, names, batch_size, device, group=8):
    """Hard-negative eval: does the true answer beat its own (up to 3) hard negatives?

    Also reports in-batch retrieval top-1 among `batch_size` candidates so the
    number is comparable with the training batches.
    """
    clm.eval()
    loss_sum, correct, retrieval_correct, retrieval_count, count = 0.0, 0, 0, 0, 0
    for g in range(0, len(names), group):
        data = load_group(stage1_dir, stage2_dir, names[g:g + group], validation=True)
        if data is None:
            continue
        S, A, N, M, _ = data
        for i in range(0, len(S), batch_size):
            s, a = S[i:i + batch_size].to(device).float(), A[i:i + batch_size].to(device).float()
            n, m = N[i:i + batch_size].to(device).float(), M[i:i + batch_size].to(device)
            se, ae, ne = embed(clm, s, a, n)
            scale = clm.scale()
            pos = scale * (se * ae).sum(-1, keepdim=True)
            neg = (scale * (se[:, None, :] * ne).sum(-1)).masked_fill(~m, -torch.inf)
            scores = torch.cat([pos, neg], dim=1)
            zeros = torch.zeros(len(s), dtype=torch.long, device=device)
            loss_sum += F.cross_entropy(scores, zeros, reduction="sum").item()
            correct += (scores.argmax(1) == 0).sum().item()
            count += len(s)
            if len(s) > 1:
                retrieval = (se @ ae.T).argmax(1) == torch.arange(len(s), device=device)
                retrieval_correct += retrieval.sum().item()
                retrieval_count += len(s)
    return {
        "loss": loss_sum / max(count, 1),
        "hard_negative_accuracy": correct / max(count, 1),
        "in_batch_top1": retrieval_correct / max(retrieval_count, 1),
        "count": count,
    }


def main():
    p = argparse.ArgumentParser(description="Train Stage 2 projection heads with hard negatives")
    p.add_argument("--stage1-cache", default="stage1_cache")
    p.add_argument("--stage2-cache", default="stage2_cache_aligned")
    p.add_argument("--checkpoint", default="stage1_head_training_3m_lr3e5/best.pt")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--chunks-per-group", type=int, default=4)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--output-dir", default="stage2_head_training_v2")
    p.add_argument("--limit-chunks", type=int, default=None, help="smoke test: use only the first N chunks")
    args = p.parse_args()

    stage1_dir, stage2_dir, out = Path(args.stage1_cache), Path(args.stage2_cache), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(f.name for f in stage2_dir.glob("chunk_*.pt"))
    assert names, f"no chunks in {stage2_dir}"
    missing = [n for n in names if not (stage1_dir / n).exists()]
    assert not missing, f"stage1 cache missing {len(missing)} chunks, e.g. {missing[:3]}"
    if args.limit_chunks:
        names = names[:args.limit_chunks]
    device = torch.device(args.device)

    clm, init_epoch = load_heads(args.checkpoint)
    clm.to(device)
    optimizer = torch.optim.AdamW(clm.parameters(), lr=args.lr, weight_decay=0.0)

    latest, best = out / "latest.pt", out / "best.pt"
    start_epoch, start_group, step, best_loss = 0, 0, 0, float("inf")
    history = {"config": vars(args), "init_epoch": init_epoch, "baseline": None, "epochs": []}
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        clm.load_state_dict(saved["clm"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch, start_group, step = saved["epoch"], saved["next_group"], saved["step"]
        best_loss, history = saved["best_validation_loss"], saved["history"]
        print(f"Resuming at epoch {start_epoch + 1}, group {start_group + 1}", flush=True)
    else:
        print(f"Init from {args.checkpoint} (Stage 1 epoch {init_epoch}); {len(names)} chunks", flush=True)
        t = time.time()
        history["baseline"] = evaluate(clm, stage1_dir, stage2_dir, names, args.batch_size, device)
        print(f"Baseline (Stage 1 heads): {json.dumps(history['baseline'])} [{time.time() - t:.0f}s]", flush=True)

    for epoch in range(start_epoch, args.epochs):
        order = names.copy()
        random.Random(2026 + epoch).shuffle(order)
        groups = [order[i:i + args.chunks_per_group] for i in range(0, len(order), args.chunks_per_group)]
        t0, losses = time.time(), []
        for gi in range(start_group if epoch == start_epoch else 0, len(groups)):
            data = load_group(stage1_dir, stage2_dir, groups[gi], validation=False)
            if data is None:
                continue
            S, A, N, M, D = data
            perm = torch.randperm(len(S))
            clm.train()
            for i in range(0, len(perm), args.batch_size):
                idx = perm[i:i + args.batch_size]
                if len(idx) < 2:
                    continue
                s, a = S[idx].to(device).float(), A[idx].to(device).float()
                n, m = N[idx].to(device).float(), M[idx].to(device)
                doc = doc_index([D[j] for j in idx.tolist()], device)
                optimizer.zero_grad(set_to_none=True)
                loss = training_loss(clm, s, a, n, m, doc)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clm.parameters(), 1.0)
                optimizer.step()
                step += 1
                losses.append(loss.item())
            torch.save({"clm": clm.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                        "next_group": gi + 1, "step": step, "best_validation_loss": best_loss,
                        "history": history}, latest)
            if (gi + 1) % 10 == 0 or gi + 1 == len(groups):
                recent = losses[-50:]
                print(f"Epoch {epoch + 1}/{args.epochs} group {gi + 1}/{len(groups)} step {step} "
                      f"train_loss(last50)={sum(recent) / len(recent):.4f} [{time.time() - t0:.0f}s]", flush=True)

        val = evaluate(clm, stage1_dir, stage2_dir, names, args.batch_size, device)
        row = {"epoch": epoch + 1, "train_loss": sum(losses) / max(len(losses), 1), **{f"val_{k}": v for k, v in val.items()}}
        history["epochs"].append(row)
        print(f"Epoch {epoch + 1}: {json.dumps(row)}", flush=True)
        payload = {"clm": clm.state_dict(), "epoch": epoch + 1, "validation_loss": val["loss"],
                   "validation_accuracy": val["hard_negative_accuracy"], "validation_in_batch_top1": val["in_batch_top1"],
                   "init_checkpoint": args.checkpoint, "backbone": "google/gemma-4-12B"}
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            torch.save(payload, best)
            print("  -> new best", flush=True)
        torch.save({"clm": clm.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1,
                    "next_group": 0, "step": step, "best_validation_loss": best_loss, "history": history}, latest)
        (out / "history.json").write_text(json.dumps(history, indent=2))

    (out / "history.json").write_text(json.dumps(history, indent=2))
    print("Stage 2 training complete.", flush=True)


if __name__ == "__main__":
    main()
