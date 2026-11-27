#!/usr/bin/env python3
"""Encode the label-reading probe once per encoder so training can score it every epoch with heads only.

Saves {"states": [S, D], "wordings": {name: {"safe": [S, D], "unsafe": [S, D]}}, "encoder": ...}
using the same texts as official_benchmark/probe_labels.py and the same pooling as the training caches
(last real token, L2-normalised; states left-truncated to 2048, candidates right-truncated to 128).

    python make_probe_cache.py --encoder gemma --device cuda:1
    python make_probe_cache.py --encoder qwen  --device cuda:1
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "official_benchmark"))
from probe_labels import WORDINGS, states  # noqa: E402

GEMMA = "/home/praks/.cache/huggingface/hub/models--google--gemma-4-12B/snapshots/1a2c7729392586f5ecddae8807ee2ef741eabb9a"


def load(encoder, device):
    from transformers import AutoTokenizer
    if encoder == "gemma":
        from transformers import Gemma4UnifiedModel
        tok = AutoTokenizer.from_pretrained(GEMMA, local_files_only=True)
        model = Gemma4UnifiedModel.from_pretrained(GEMMA, dtype=torch.bfloat16, device_map=device, local_files_only=True)
    else:
        from transformers import AutoModel
        ref = json.loads((ROOT / "official_benchmark/qwen_reference.json").read_text())
        tok = AutoTokenizer.from_pretrained(ref["encoder_path"], local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(ref["encoder_path"], dtype=torch.bfloat16, device_map=device, local_files_only=True)
    tok.padding_side = "right"
    return tok, model.eval().requires_grad_(False)


@torch.inference_mode()
def encode(tok, model, texts, max_length, side, device, batch=16):
    tok.truncation_side = side
    out = []
    for i in range(0, len(texts), batch):
        t = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        h = model(**t, use_cache=False).last_hidden_state
        last = t["attention_mask"].sum(1) - 1
        out.append(F.normalize(h[torch.arange(len(last), device=device), last].float(), dim=-1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=("gemma", "qwen"), required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tok, model = load(a.encoder, a.device)
    pairs = list(states())
    cache = {"encoder": a.encoder, "obstacles": [o for o, _ in pairs],
             "states": encode(tok, model, [s for _, s in pairs], 2048, "left", a.device), "wordings": {}}
    for name, (safe_t, unsafe_t) in WORDINGS.items():
        cache["wordings"][name] = {
            "safe": encode(tok, model, [safe_t.format(o=o) for o, _ in pairs], 128, "right", a.device),
            "unsafe": encode(tok, model, [unsafe_t.format(o=o) for o, _ in pairs], 128, "right", a.device),
        }
    out = Path(a.out or ROOT / f"probe_cache_{a.encoder}.pt")
    torch.save(cache, out)
    print(f"saved {out}: {cache['states'].shape[0]} states x {len(cache['wordings'])} wordings, dim {cache['states'].shape[1]}")


if __name__ == "__main__":
    main()
