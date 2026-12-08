"""Zero-shot System One scorer shared by every benchmark in zeroshot/: one frozen encoder + state/action heads.

    sys1 = System("clm", "cuda:0")                                   # CLM-v0.1-8B: Qwen3-8B + official heads
    sys1 = System("../layer_gemma_L36_s0/best_replay.pt", "cuda:1")  # ours: Gemma 4 12B layer 36 + our heads
    z_s = sys1.states(texts, max_length=2048)        # [N, 512], L2-normalised (left-truncated)
    z_a = sys1.actions(texts, max_length=128)        # [N, 512], L2-normalised (right-truncated)
    sys1.logit_scale                                  # softmax temperature the heads were trained with

Pooling is the training recipe: last real token, L2-normalised, then the head. For Gemma _L<n> checkpoints the
forward pass stops after decoder layer n (encode_layers.LayerTap). Encoder vectors are cached on disk per
(max_length, side, text) in zeroshot/cache/<encoder>.pt, so re-running a benchmark only runs the heads; the encoder
itself is loaded on the first cache miss. `sys1.load_heads(ckpt)` swaps in another checkpoint on the same encoder.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "official_benchmark"))
from encode_layers import LayerTap, encode  # noqa: E402
from make_probe_cache import load  # noqa: E402
import official_qwen_heads as official  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"


class ProjectionHead(nn.Module):  # train_stage1.py architecture
    def __init__(self, d, width=1536, out=512):
        super().__init__()
        self.input_layer, self.hidden_layer = nn.Linear(d, width), nn.Linear(width, width)
        self.layer_norm, self.output_layer = nn.LayerNorm(width), nn.Linear(width, out)

    def forward(self, x):
        x = F.gelu(self.input_layer(x.float()))
        return self.output_layer(F.gelu(self.layer_norm(self.hidden_layer(x))))


class _NoTap:
    got = {}


class System:
    def __init__(self, which, device):
        self.device = device
        self.load_heads(which)
        self.tok = self.model = self.tap = None  # loaded on the first cache miss
        self.key = self.layer if self.layer else "last"
        self.cache_path = CACHE / f"{self.encoder}.pt"
        self.cache = torch.load(self.cache_path, weights_only=False) if self.cache_path.exists() else {}
        self.new = 0

    def load_heads(self, which):
        """Load the state/action heads of `which` ("clm" or a checkpoint). Swapping heads keeps the encoder and
        its vector cache, so it must not change the encoder."""
        before = getattr(self, "encoder", None)
        self.name = which
        if which == "clm":
            ref = json.loads((ROOT / "official_benchmark/qwen_reference.json").read_text())
            ck = torch.load(ref["head_path"], map_location="cpu", weights_only=True)
            c = ck["cfg"]
            kw = dict(width=c["width"], depth=c["depth"], proj=c.get("projection_dim", 512),
                      activation=c.get("activation", "gelu"), layernorm=c.get("layernorm", False),
                      residual=c.get("residual", False), hidden=c.get("hidden_size", 4096))
            self.heads = []
            for k in ("state_head", "action_head"):
                h = official.make_head(**kw)
                h.load_state_dict(ck[k])
                self.heads.append(h.eval().to(self.device))
            self.logit_scale = float(torch.as_tensor(ck["logit_scale"]).float().exp().clamp(max=100))
            self.encoder, self.layer = "qwen", None
        else:
            ck = torch.load(which, map_location="cpu", weights_only=False)
            w = ck["clm"] if "clm" in ck else {  # train_stage3.py layout: separate head state dicts
                **{f"{h}.{n}": v for h in ("state_head", "action_head") for n, v in ck[h].items()},
                "logit_scale": torch.as_tensor(ck["logit_scale"])}
            d = w["state_head.input_layer.weight"].shape[1]
            self.heads = []
            for k in ("state_head.", "action_head."):
                h = ProjectionHead(d)
                h.load_state_dict({n[len(k):]: v for n, v in w.items() if n.startswith(k)})
                self.heads.append(h.eval().to(self.device))
            self.logit_scale = float(w["logit_scale"].float().exp().clamp(max=100))
            self.encoder = ck.get("encoder") or {3840: "gemma", 4096: "qwen"}[d]
            self.layer = int(self.encoder.partition("_L")[2]) if "_L" in self.encoder else None
        assert before in (None, self.encoder), f"{which}: encoder {self.encoder}, this System encodes {before}"

    def _load_encoder(self):
        self.tok, self.model = load(self.encoder, self.device)
        self.tap = LayerTap(self.model, [self.layer]) if self.layer else _NoTap()

    def _vectors(self, texts, max_length, side):
        keys = [(max_length, side, t) for t in texts]
        miss = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if miss and self.model is None:
            self._load_encoder()
        for i in range(0, len(miss), 4096):  # bounded RAM per call; save as we go
            part = miss[i:i + 4096]
            v = encode(self.tok, self.model, self.tap, [k[2] for k in part], max_length, side, self.device)[self.key]
            self.cache.update(zip(part, v))
            self.new += len(part)
            self.save()
        return torch.stack([self.cache[k] for k in keys]) if keys else torch.empty(0, 1)

    def save(self):
        if self.new:
            CACHE.mkdir(exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            torch.save(self.cache, tmp)
            tmp.replace(self.cache_path)
            self.new = 0

    @torch.no_grad()
    def _project(self, head, v):
        return torch.cat([F.normalize(head(v[i:i + 4096].to(self.device).float()), dim=-1).cpu()
                          for i in range(0, len(v), 4096)])

    def states(self, texts, max_length=2048):
        return self._project(self.heads[0], self._vectors(texts, max_length, "left"))

    def actions(self, texts, max_length=128):
        return self._project(self.heads[1], self._vectors(texts, max_length, "right"))
