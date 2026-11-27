#!/usr/bin/env python3
"""Replay probe: score head checkpoints offline on the real T-Rex questions, by situation.

The questions come from official_benchmark/collect_replay.py (the planner plays, with random
actions mixed in, and every state + labelled criteria text is recorded). They are encoded once per
encoder; scoring a checkpoint then takes the heads only (well under a second).

For each question the model's top option is compared with the planner's labels:
  agree   top option is the planner's Best (mid-air, jump and run count as the same, as in the harness)
  unsafe  top option is labelled Unsafe
reported per situation (air_unsafe, air_safe, ground_unsafe, ground_best, calm), per danger pattern
(which options are Unsafe), and as two macro averages over patterns: safe_macro (main) and
agree_macro. See score().

    python replay_probe.py cache --encoder qwen --device cuda:0
    python replay_probe.py eval --encoder qwen --checkpoints clm stage1_qwen_3m/best.pt
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT / "official_benchmark/results/replay_probe.json"
SITUATIONS = ("air_unsafe", "air_safe", "ground_unsafe", "ground_best", "calm")
ACTIONS = ("jump", "duck", "run")


def build_cache(encoder, device, replay=REPLAY, out=None):
    from make_probe_cache import encode, load, split_encoder
    layer = split_encoder(encoder)[1]
    items = json.loads(Path(replay).read_text())["items"]
    states = sorted({r["state_text"] for r in items})
    cands = sorted({t for r in items for t in r["texts"]})
    s_idx = {t: i for i, t in enumerate(states)}
    c_idx = {t: i for i, t in enumerate(cands)}
    tok, model = load(encoder, device)
    cache = {
        "encoder": encoder,
        "states": encode(tok, model, states, 2048, "left", device, layer=layer),
        "cands": encode(tok, model, cands, 128, "right", device, layer=layer),
        "state_of": torch.tensor([s_idx[r["state_text"]] for r in items]),
        "cand_of": torch.tensor([[c_idx[t] for t in r["texts"]] for r in items]),
        # per item, per option position (order of r["keys"]): is it Best / Unsafe / jump-or-run
        "best": torch.tensor([[k == r["best"] for k in r["keys"]] for r in items]),
        "unsafe": torch.tensor([[r["safe"][k] is False for k in r["keys"]] for r in items]),
        "keys": [r["keys"] for r in items],
        "situation": [r["situation"] for r in items],
    }
    out = Path(out or ROOT / f"replay_cache_{encoder}.pt")
    torch.save(cache, out)
    print(f"saved {out}: {len(items)} questions, {len(states)} states, {len(cands)} option texts")
    return cache


def pattern(keys, situation, unsafe, best):
    """(situation, which options are Unsafe, which is Best), e.g. 'ground: unsafe=duck+run best=jump'."""
    bad = "+".join(k for k, u in zip(keys, unsafe) if u) or "-"
    return f"{situation.split('_')[0]}: unsafe={bad} best={keys[int(best.float().argmax())]}"


@torch.no_grad()
def score(state_head, action_head, cache, device, min_n=10):
    """Top-option metrics on the replay questions.

    Models tend to have fixed habits ("always jump on the ground") that look right or wrong depending
    on which option happens to be unsafe, so the headline numbers average over danger *patterns*
    (which options are Unsafe), each pattern weighted equally. Doomed questions (every option Unsafe)
    are left out: no answer helps there.
      safe_macro   mean over danger patterns of P(top option is Safe)          <- main number
      agree_macro  mean over all patterns of P(top option is the planner's Best)
    """
    zs = state_head(cache["states"].to(device))
    zc = action_head(cache["cands"].to(device))
    sims = (zs[cache["state_of"].to(device)][:, None, :] * zc[cache["cand_of"].to(device)]).sum(-1)  # [N, 3]
    top = sims.argmax(1).cpu()
    rows = torch.arange(len(top))
    unsafe = cache["unsafe"][rows, top]
    agree = cache["best"][rows, top].clone()
    for i, (keys, sit) in enumerate(zip(cache["keys"], cache["situation"])):
        if sit.startswith("air") and not agree[i]:  # mid-air, jump and run do the same thing
            best = keys[int(cache["best"][i].float().argmax())]
            agree[i] = {keys[top[i]], best} <= {"jump", "run"}
    doomed = cache["unsafe"].all(1)
    by_sit, by_pat = defaultdict(list), defaultdict(list)
    for i, sit in enumerate(cache["situation"]):
        if doomed[i]:
            continue
        by_sit[sit].append(i)
        by_pat[pattern(cache["keys"][i], sit, cache["unsafe"][i], cache["best"][i])].append(i)
    out = {}
    for sit in SITUATIONS:
        idx = torch.tensor(by_sit.get(sit, []), dtype=torch.long)
        if len(idx):
            out[sit] = {"n": len(idx), "agree": round(agree[idx].float().mean().item(), 3),
                        "unsafe": round(unsafe[idx].float().mean().item(), 3)}
    pats = {}
    for name, ids in sorted(by_pat.items()):
        if len(ids) < min_n:
            continue
        idx = torch.tensor(ids)
        pats[name] = {"n": len(ids), "agree": round(agree[idx].float().mean().item(), 3),
                      "safe": round(1 - unsafe[idx].float().mean().item(), 3)}
    danger = [v["safe"] for k, v in pats.items() if "unsafe=-" not in k]
    out["patterns"] = pats
    out["safe_macro"] = round(sum(danger) / len(danger), 3)
    out["agree_macro"] = round(sum(v["agree"] for v in pats.values()) / len(pats), 3)
    return out


class _Normalize(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=-1)


def load_heads(path, device):
    """'clm' = the official CLM-v0.1-8B heads; otherwise a train_stage1.py / train_stage2.py checkpoint."""
    if path == "clm":
        sys.path.insert(0, str(ROOT / "official_benchmark"))
        import official_qwen_heads as official
        ref = json.loads((ROOT / "official_benchmark/qwen_reference.json").read_text())
        ck = torch.load(ref["head_path"], map_location="cpu", weights_only=True)
        cfg = ck["cfg"]
        kw = dict(width=cfg["width"], depth=cfg["depth"], proj=ck.get("projection_dim", cfg.get("projection_dim", 512)),
                  activation=cfg.get("activation", "gelu"), layernorm=cfg.get("layernorm", False),
                  residual=cfg.get("residual", False), hidden=cfg.get("hidden_size", 4096))
        heads = []
        for key in ("state_head", "action_head"):
            h = official.make_head(**kw)
            h.load_state_dict(ck[key])
            heads.append(nn.Sequential(h, _Normalize()).eval().to(device))
        return heads
    from train_stage1 import CLMHeads
    ck = torch.load(path, map_location="cpu", weights_only=False)
    w = ck["clm"] if "clm" in ck else {**{f"state_head.{k}": v for k, v in ck["state_head"].items()},
                                       **{f"action_head.{k}": v for k, v in ck["action_head"].items()},
                                       "logit_scale": torch.as_tensor(ck["logit_scale"])}
    clm = CLMHeads(w["state_head.input_layer.weight"].shape[1])
    clm.load_state_dict(w)
    clm.eval().to(device)
    return clm.state_head, clm.action_head


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--encoder", required=True, help="gemma, qwen, or gemma_L<layer>")
    c.add_argument("--device", default="cuda:0")
    e = sub.add_parser("eval")
    e.add_argument("--encoder", required=True, help="gemma, qwen, or gemma_L<layer>")
    e.add_argument("--checkpoints", nargs="+", required=True)
    e.add_argument("--device", default="cuda:0")
    e.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "cache":
        build_cache(a.encoder, a.device)
        return
    cache = torch.load(ROOT / f"replay_cache_{a.encoder}.pt", weights_only=False)
    results = {}
    for path in a.checkpoints:
        results[path] = score(*load_heads(path, a.device), cache, a.device)
        print(path, json.dumps(results[path]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
