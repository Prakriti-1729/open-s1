#!/usr/bin/env python3
"""Text-only probe: does a head pair prefer the Safe option text over the Unsafe one, and which words drive it?

For synthetic T-Rex states (obstacle x distance), compare the score of a safe candidate against an
unsafe candidate under several wordings. Reports the fraction of states where the SAFE text wins
(50% = can't tell them apart, below 50% = reads the labels backwards).
"""
from pathlib import Path
import json
import sys

import torch



def harness(device="cuda:0"):
    """Import the benchmark harness lazily (it is heavy), pointing encoder and heads at `device`."""
    import benchmark_honest as bh
    bh.ENCODER_DEVICE = bh.HEAD_DEVICE = device
    return bh

OBSTACLES = ["small cactus", "2 small cacti", "3 small cacti", "large cactus", "2 large cacti",
             "3 large cacti", "low bird", "middle bird", "high bird"]
DISTANCES = [40, 80, 120, 160, 220, 300]
INSTR = "Choose the best safe action for the dinosaur."

WORDINGS = {
    "full (harness)":        ("Safe. Clears the {o}. Best.", "Unsafe. Hits the {o}. Collision."),
    "notes only":            ("Clears the {o}.", "Hits the {o}."),
    "Safe/Unsafe only":      ("Safe.", "Unsafe."),
    "Best/Collision only":   ("Best.", "Collision."),
    "plain English":         ("This avoids the {o} safely.", "This crashes into the {o}."),
    "guided (harness)":      ("Best: clears the {o}, safe.", "Collision: hits the {o}."),
}


def states():
    for o in OBSTACLES:
        for d in DISTANCES:
            yield o, f"Dino runner game. {o[0].upper()}{o[1:]} ahead, {d} px away.\n\n{INSTR}"


@torch.no_grad()
def probe(brain):
    be = brain.backend
    out = {}
    pairs = list(states())
    z_s = brain.state_head(be._encode([s for _, s in pairs], max_length=2048, side="left").to(brain.device))
    for name, (safe_t, unsafe_t) in WORDINGS.items():
        safe = [safe_t.format(o=o) for o, _ in pairs]
        unsafe = [unsafe_t.format(o=o) for o, _ in pairs]
        z_a = brain.action_head(be._encode(safe, 128, "right").to(brain.device))
        z_u = brain.action_head(be._encode(unsafe, 128, "right").to(brain.device))
        margin = brain.logit_scale * ((z_s * z_a).sum(-1) - (z_s * z_u).sum(-1))
        out[name] = {"safe_wins": round((margin > 0).float().mean().item(), 3),
                     "mean_logit_margin": round(margin.mean().item(), 2)}
    return out


def swap_heads(brain, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "clm" in ck:
        w = ck["clm"]
        brain.state_head.load_state_dict({k[11:]: v for k, v in w.items() if k.startswith("state_head.")})
        brain.action_head.load_state_dict({k[12:]: v for k, v in w.items() if k.startswith("action_head.")})
        ls = w["logit_scale"]
    else:
        brain.state_head.load_state_dict(ck["state_head"])
        brain.action_head.load_state_dict(ck["action_head"])
        ls = ck["logit_scale"]
    brain.logit_scale = float(torch.as_tensor(ls).detach().float().exp().clamp(max=100.0))


if __name__ == "__main__":
    root = str(Path(__file__).resolve().parents[1]) + "/"
    ckpts = {"stage1": root + "stage1_head_training_3m_lr3e5/best.pt",
             "stage2": root + "stage2_head_training_v2/best.pt",
             "stage3": root + "stage3_head_training_now/best.pt"}
    bh = harness()
    results = {}
    brain = bh.SystemOneBrain(ckpts["stage1"], device="cuda:0")
    for name, path in ckpts.items():
        swap_heads(brain, path)
        results[name] = probe(brain)
        print(name, json.dumps(results[name]), flush=True)
    del brain
    torch.cuda.empty_cache()
    results["clm"] = probe(bh.QwenCLMBrain(device="cuda:0"))
    print("clm", json.dumps(results["clm"]), flush=True)
    json.dump(results, open(root + "official_benchmark/results/label_probe.json", "w"), indent=1)
