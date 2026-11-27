#!/usr/bin/env python3
"""Benchmark System One model against T-Rex game - honest version with policies."""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
import io

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/praks/work/system-one/official_benchmark/clm_reference/examples/t_rex")
from trex.brain import LocalBrain
from trex.course import StagedCourse
from trex.engine import FPS, FRAME_MS
from trex.pilot import Arena, Pilot
from trex.planner import snapshot

sys.path.insert(0, "/home/praks/work/system-one/official_benchmark/clm_reference/src")
from clm.schema import build_pairs
sys.path.insert(0, "/home/praks/work/system-one/official_benchmark")  # same state/candidate text layout as the CLM server
import threading


ENCODER_DEVICE = "cuda:1"  # overridden by --encoder-device
HEAD_DEVICE = "cuda:0"     # overridden by --head-device
VECTOR_CACHE = {}          # (encoder, max_length, side, text) -> encoder vector; see SystemOneBackend._encode
VECTOR_CACHE_NEW = set()
_ENCODERS = {}             # encoder name -> (tokenizer, model), loaded once per process on first use


def get_encoder(name):
    """name: qwen, gemma, or gemma_L<layer> (same Gemma model; _encode picks the layer)."""
    name = name.partition("_L")[0]
    if name not in _ENCODERS:
        from transformers import AutoTokenizer
        if name == "qwen":
            from transformers import AutoModel
            ref = json.loads(Path("/home/praks/work/system-one/official_benchmark/qwen_reference.json").read_text())
            tokenizer = AutoTokenizer.from_pretrained(ref["encoder_path"], local_files_only=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModel.from_pretrained(ref["encoder_path"], dtype=torch.bfloat16, device_map=ENCODER_DEVICE,
                                              local_files_only=True)
        else:
            from transformers import Gemma4UnifiedModel
            path = "/home/praks/.cache/huggingface/hub/models--google--gemma-4-12B/snapshots/1a2c7729392586f5ecddae8807ee2ef741eabb9a"
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = Gemma4UnifiedModel.from_pretrained(path, dtype=torch.bfloat16, device_map=ENCODER_DEVICE,
                                                       local_files_only=True, low_cpu_mem_usage=True)
        tokenizer.padding_side = "right"
        _ENCODERS[name] = (tokenizer, model.eval().requires_grad_(False))
    return _ENCODERS[name]


def load_vector_cache(path):
    if path and Path(path).exists():
        VECTOR_CACHE.update(torch.load(path, map_location="cpu", weights_only=False))
        print(f"vector cache: {len(VECTOR_CACHE)} texts from {path}", flush=True)


def save_vector_cache(path):
    if path and VECTOR_CACHE_NEW:
        torch.save({k: v.detach().cpu() for k, v in VECTOR_CACHE.items()}, path)
        print(f"vector cache: +{len(VECTOR_CACHE_NEW)} new, {len(VECTOR_CACHE)} texts saved to {path}", flush=True)
        VECTOR_CACHE_NEW.clear()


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


class SystemOneBrain(LocalBrain):
    """Brain using System One projection heads"""
    
    def __init__(self, checkpoint_path, device="cuda:0", candidates="labeled", inflight=1, **options):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.candidates = candidates
        
        # Load checkpoint
        with open(checkpoint_path, "rb") as f:
            buffer = io.BytesIO(f.read())
        checkpoint = torch.load(buffer, map_location="cpu")
        if "clm" in checkpoint:
            clm_weights = checkpoint["clm"]
        else:
            clm_weights = checkpoint
        
        # Input width comes from the checkpoint: 3840 = Gemma 4 12B, 4096 = Qwen3-8B (heads from train_stage1.py)
        first = clm_weights["state_head.input_layer.weight"] if "clm" in checkpoint else checkpoint["state_head"]["input_layer.weight"]
        input_dim = first.shape[1]
        self.encoder = checkpoint.get("encoder") or {3840: "gemma", 4096: "qwen"}[input_dim]
        self.state_head = ProjectionHead(input_dim, 1536, 512).to(device)
        self.action_head = ProjectionHead(input_dim, 1536, 512).to(device)
        
        # Load weights (handle both formats)
        if "clm" in checkpoint:
            state_dict = {k.replace("state_head.", ""): v for k, v in clm_weights.items() if k.startswith("state_head.")}
            action_dict = {k.replace("action_head.", ""): v for k, v in clm_weights.items() if k.startswith("action_head.")}
        else:
            state_dict = checkpoint["state_head"]
            action_dict = checkpoint["action_head"]
        
        self.state_head.load_state_dict(state_dict)
        self.action_head.load_state_dict(action_dict)
        
        logit_scale = clm_weights.get("logit_scale", torch.tensor(3.1857))
        self.logit_scale = float(torch.exp(logit_scale.clamp(max=100.0)))
        
        # Setup planner
        from trex.planner import Planner
        self.planner = Planner()
        self.inflight = max(1, int(inflight))
        
        self.backend = SystemOneBackend(self)
        
        self.name = "systemone-latest"
        self.model = "systemone-latest"
        self.detail = f"{checkpoint_path}"
        self.usd_per_token = 0.0
        
        self.state_head.eval()
        self.action_head.eval()


class QwenCLMBrain(LocalBrain):
    """Reference CLM-v0.1-8B: Qwen3-8B last-token encoder + official heads, same backend code path."""

    def __init__(self, device="cuda:0", candidates="labeled", inflight=1, **options):
        import official_qwen_heads as official
        ref = json.loads(Path("/home/praks/work/system-one/official_benchmark/qwen_reference.json").read_text())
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
        self.state_head, self.action_head = heads
        self.logit_scale = float(torch.as_tensor(ck["logit_scale"]).float().exp().clamp(max=100.0))
        self.device, self.candidates, self.encoder = device, candidates, "qwen"
        self.checkpoint_path = ref["head_path"]
        from trex.planner import Planner
        self.planner = Planner()
        self.inflight = max(1, int(inflight))
        self.backend = SystemOneBackend(self)
        self.name = self.model = "qwen-clm-v0.1-8b"
        self.detail = ref["head_path"]
        self.usd_per_token = 0.0


class _Normalize(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=-1)


class PolicyBrain(LocalBrain):
    """Brain that follows a fixed policy instead of learning."""
    
    def __init__(self, policy: str, device="cuda:0", **options):
        self.policy = policy
        self.inflight = 1
        
        from trex.planner import Planner
        self.planner = Planner()
        
        self.name = f"policy-{policy}"
        self.model = f"policy-{policy}"
        self.detail = f"Policy: {policy}"
        self.usd_per_token = 0.0
        
        self.backend = PolicyBackend(self)


class SystemOneBackend:
    """Backend that uses System One projection heads with actual Gemma encoding"""
    
    def __init__(self, brain):
        self.brain = brain
        self.name = "SystemOne"
        self.model = "systemone-latest"
        self.detail = f"{brain.checkpoint_path}"
        self.usd_per_token = 0.0
        self.encode_ms_list = []
        self.head_ms_list = []
        
        self.encoder_name = getattr(brain, "encoder", "gemma")
        self.lock = threading.Lock()  # one GPU, one forward at a time
        self.candidate_cache = {}  # candidate text -> projected action embedding (heads are frozen)

        # Old behaviour (--candidates fixed): three generic sentences, planner labels ignored.
        fixed_texts = [
            "Dino runner game. Jump to avoid obstacles.",
            "Dino runner game. Duck to avoid high obstacles.",
            "Dino runner game. Run to maintain speed.",
        ]
        self.fixed_actions = self._encode(fixed_texts, max_length=128, side="right")

    def _encode(self, texts, max_length, side):
        """Last-real-token encoder embeddings, L2-normalised, same recipe as the training caches.

        With --vector-cache, texts seen before (in any run, by any heads on the same encoder) are not
        re-encoded: the encoder is frozen, so its output depends only on the text. In lockstep the
        game waits for every answer, so this changes nothing about play, only the wall-clock time.
        """
        keys = [(self.encoder_name, max_length, side, t) for t in texts]
        missing = [k for k in dict.fromkeys(keys) if k not in VECTOR_CACHE]
        if missing:
            tokenizer, model = get_encoder(self.encoder_name)
            tokenizer.truncation_side = side
            tokens = tokenizer([k[3] for k in missing], return_tensors="pt", padding=True, truncation=True,
                               max_length=max_length)
            tokens = {k: v.to(ENCODER_DEVICE) for k, v in tokens.items()}
            layer = self.encoder_name.partition("_L")[2]  # gemma_L24: hidden state after decoder layer 24
            with torch.inference_mode():
                output = model(**tokens, use_cache=False, output_hidden_states=bool(layer))
                hidden = output.hidden_states[int(layer)] if layer else output.last_hidden_state
                last = tokens["attention_mask"].sum(dim=1) - 1
                rows = torch.arange(len(missing), device=last.device)
                vectors = F.normalize(hidden[rows, last].float(), p=2, dim=-1)
            for k, v in zip(missing, vectors):
                VECTOR_CACHE[k] = v.cpu()
                VECTOR_CACHE_NEW.add(k)
        return torch.stack([VECTOR_CACHE[k] for k in keys]).to(ENCODER_DEVICE)

    def _project_candidates(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.candidate_cache]
        if missing:
            emb = self._encode(missing, max_length=128, side="right").to(self.brain.device)
            with torch.no_grad():
                z = self.brain.action_head(emb)
            for t, row in zip(missing, z):
                self.candidate_cache[t] = row
        return torch.stack([self.candidate_cache[t] for t in texts])

    def ask(self, state, questions):
        with self.lock:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if self.brain.candidates == "labeled":
                # CLM wire format: state head sees "facts\n\ninstructions", action head sees each
                # option's criteria text ("Safe. Clears the cactus. Best." / "Unsafe. ... Collision.").
                state_text, keys, texts = build_pairs(state, questions)["action"]
                state_emb = self._encode([state_text], max_length=2048, side="left")
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.no_grad():
                    z_state = self.brain.state_head(state_emb.to(self.brain.device))
                    z_actions = self._project_candidates(texts)
            else:
                facts = state if isinstance(state, str) else f"Dino runner game. {state}"
                keys = ["jump", "duck", "run"]
                state_emb = self._encode([facts], max_length=2048, side="left")
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.no_grad():
                    z_state = self.brain.state_head(state_emb.to(self.brain.device))
                    z_actions = self.brain.action_head(self.fixed_actions.to(self.brain.device))
            with torch.no_grad():
                scores = self.brain.logit_scale * (z_state @ z_actions.T).squeeze(0)
                probs = torch.softmax(scores, dim=0).tolist()
            torch.cuda.synchronize()
            t2 = time.perf_counter()

        self.encode_ms_list.append((t1 - t0) * 1000)
        self.head_ms_list.append((t2 - t1) * 1000)
        probabilities = {a: 0.0 for a in ("jump", "duck", "run")}
        probabilities.update({k: float(p) for k, p in zip(keys, probs)})
        # inference_ms reported to the harness = encode + heads (the whole model call)
        return {"action": {"probabilities": probabilities}}, (t2 - t0) * 1000, 0
    
    def close(self):
        pass


class PolicyBackend:
    """Backend that implements policy-based decisions."""
    
    def __init__(self, brain):
        self.brain = brain
        self.name = f"policy-{brain.policy}"
        self.model = f"policy-{brain.policy}"
        self.detail = f"Policy: {brain.policy}"
        self.usd_per_token = 0.0
    
    def ask(self, state, questions):
        actions = ["jump", "duck", "run"]
        
        if self.brain.policy == "random":
            action = random.choice(actions)
        elif self.brain.policy == "always_run":
            action = "run"
        elif self.brain.policy == "always_jump":
            action = "jump"
        elif self.brain.policy == "planner":
            if hasattr(self.brain, 'game') and self.brain.game:
                snap = snapshot(self.brain.game, "run")
                action = self.brain.planner.plan(snap, (1, 1), (1, 1)).best
            else:
                raise ValueError("Planner policy requires a valid game state (use --model instead)")
        else:
            action = "run"
        
        probabilities = {a: 0.0 for a in actions}
        probabilities[action] = 1.0
        
        return {"action": {"probabilities": probabilities}}, 0, 0
    
    def close(self):
        pass


def play_model(model_path, policy, use_model, policy_checkpoint, seed: int, duration: float, *, shield: bool, lockstep: int | None, 
               inflight: int, course_style: str, prompt: str, candidates: str = "labeled", trace_path: str | None = None) -> dict:
    if policy == "clm":
        brain = QwenCLMBrain(device=HEAD_DEVICE, candidates=candidates, inflight=inflight)
    elif policy in ("stage3", "stage1", "stage2"):
        brain = SystemOneBrain(policy_checkpoint, device=HEAD_DEVICE, candidates=candidates, inflight=inflight)
    else:
        brain = PolicyBrain(policy, device="cuda:0")
    
    pilot = Pilot(brain, guarded=shield, prompt=prompt, lockstep=lockstep, seed=seed,
                  course=StagedCourse(seed) if course_style == "staged" else None)
    
    # Set up timing for policy brain
    if policy and policy not in ("stage3", "stage1", "stage2", "clm"):
        typical = 30.0
        pilot.latency_frames = int(typical / FRAME_MS)
        pilot.typical_frames = typical
        pilot.interval_frames = max(1.0, typical)
        pilot.jitter_frames = max(1.0, typical + 1 - pilot.latency_frames)
    
    decisions_log = []
    if trace_path:
        original_record = pilot.stats.record

        def record(decision):
            decisions_log.append({
                "seq": decision.seq, "run": decision.run, "view_frame": decision.view_frame,
                "proposed": decision.proposed, "executed": decision.executed, "best": decision.best,
                "safe": decision.safe, "probabilities": decision.probabilities, "threat": decision.threat,
                "airborne": decision.airborne, "agreed": decision.agreed, "intervened": decision.intervened,
                "arrival_intervened": getattr(decision, "arrival_intervened", False), "robust": decision.robust,
                "latency_frames": decision.latency_frames, "latency_ms": round(decision.latency_ms, 2),
                "expected_first": decision.expected_first, "inference_ms": round(decision.inference_ms, 2),
            })
            return original_record(decision)

        pilot.stats.record = record

    arena = Arena([pilot], lockstep=lockstep)
    try:
        # Warm up with a real request (planner-built state + labelled criteria), as the harness sends it.
        from trex.backends import build_question
        warm_state, warm_questions = build_question(
            brain.planner.plan(snapshot(pilot.game, "run"), (1, 1), (1, 1)), prompt)
        for _ in range(3):
            brain.backend.ask(warm_state, warm_questions)
        if hasattr(brain.backend, "encode_ms_list"):
            brain.backend.encode_ms_list.clear()
            brain.backend.head_ms_list.clear()
        
        arena.start()
        frames = int(duration * FPS)
        while (arena.game_frames[0] if lockstep else arena.frame) < frames:
            arena.advance()
            pilot.game.drain_events()
            time.sleep(0.002)
        report = arena.report()
    finally:
        pilot.close()
    
    p = report["players"][brain.name]
    game = pilot.game
    if trace_path:
        with open(trace_path, "w") as f:
            json.dump({"seed": seed, "decisions": decisions_log, "crashes": pilot.stats.crashes,
                       "events": list(pilot.events)}, f, default=str)
    
    # Get timing info
    encode_ms_list = getattr(brain.backend, 'encode_ms_list', [])
    head_ms_list = getattr(brain.backend, 'head_ms_list', [])
    encode_ms_p50 = statistics.median(encode_ms_list) if encode_ms_list else 0
    head_ms_p50 = statistics.median(head_ms_list) if head_ms_list else 0
    
    return {"seed": seed, "survived": game.deaths == 0, "deaths": game.deaths,
            "best_score": p["best_score"], "scores": p["scores"] + ([game.score] if not game.crashed else []),
            "decisions": p["decisions"], "agreement_with_planner": p["agreement_with_planner"],
            "latency_ms_p50": p["latency_ms_p50"], "latency_ms_p95": p["latency_ms_p95"], "model_ms_p50": p["model_ms_p50"],
            "answers_discarded": p["answers_discarded"], "errors": p["errors"], "last_error": p["last_error"],
            "best_effort_decisions": p["best_effort_decisions"], "shield_interventions": p["shield_interventions"],
            "arrival_saves": p["arrival_saves"], "emergency_saves": p["emergency_saves"],
            "input_tokens": p["input_tokens"], "game_seconds": round(arena.game_frames[0] / FPS, 1),
            "wall_seconds": report["seconds"], "host_stall_seconds_dropped": report["host_stall_seconds_dropped"],
            "model": p["model"], "endpoint": p["where"],
            "encode_ms_p50": encode_ms_p50, "head_ms_p50": head_ms_p50}


def main():
    ap = argparse.ArgumentParser(description="Benchmark System One on T-Rex")
    ap.add_argument("--model", choices=("stage1", "stage3"), default=None)
    ap.add_argument("--policy", choices=("random", "always_run", "always_jump", "planner", "stage1", "stage2", "stage3", "clm"))
    ap.add_argument("--checkpoint", default=None, help="override the heads checkpoint for stage1/2/3")
    ap.add_argument("--candidates", choices=("labeled", "fixed"), default="labeled",
                    help="labeled: score the planner's option texts like CLM; fixed: old three generic sentences")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--guard", action="store_true", default=True, help="Use guard (shield) or not")
    ap.add_argument("--no-guard", action="store_true", help="Disable guard (shield)")
    ap.add_argument("--lockstep", type=int, default=None)
    ap.add_argument("--inflight", type=int, default=1)
    ap.add_argument("--course-style", choices=("original", "staged"), default="original")
    ap.add_argument("--prompt", choices=("labeled", "guided"), default="labeled")
    ap.add_argument("--out", default=None)
    ap.add_argument("--encoder-device", default="cuda:1")
    ap.add_argument("--head-device", default="cuda:0")
    ap.add_argument("--trace", default=None, help="directory: write per-seed decision + crash traces")
    ap.add_argument("--vector-cache", default=None,
                    help="file of encoder vectors keyed by text, read at start and extended at the end; "
                         "only use with --lockstep (in real time, encode latency is part of the test)")
    args = ap.parse_args()
    if args.vector_cache and not args.lockstep:
        ap.error("--vector-cache only makes sense with --lockstep")
    load_vector_cache(args.vector_cache)
    
    global ENCODER_DEVICE, HEAD_DEVICE
    ENCODER_DEVICE, HEAD_DEVICE = args.encoder_device, args.head_device
    # Handle guard flag
    guard = not args.no_guard
    if args.model and not args.policy:
        args.policy = args.model  # before, --model alone fell through to PolicyBrain(None) == always run
    
    # Set up model path and name if using model
    model_path = None
    model_name = None
    use_model = args.model is not None
    
    if use_model:
        if args.model == "stage1":
            model_path = "/home/praks/work/system-one/stage1_head_training_3m_lr3e5/best.pt"
            model_name = "systemone-stage1"
        else:
            model_path = "/home/praks/work/system-one/stage3_head_training_now/best.pt"
            model_name = "systemone-stage3"
    
    # For policy=stage3, use stage3 checkpoint; for policy=stage1, use stage1 checkpoint
    policy_checkpoint = None
    if args.policy == "stage3":
        policy_checkpoint = "/home/praks/work/system-one/stage3_head_training_now/best.pt"
    elif args.policy == "stage1":
        policy_checkpoint = "/home/praks/work/system-one/stage1_head_training_3m_lr3e5/best.pt"
    elif args.policy == "stage2":
        policy_checkpoint = "/home/praks/work/system-one/stage2_head_training_v2/best.pt"
    if args.checkpoint:
        policy_checkpoint = args.checkpoint
    
    if args.trace:
        Path(args.trace).mkdir(parents=True, exist_ok=True)
    results, summary = [], {}
    mode = f"lockstep{args.lockstep}" if args.lockstep else "realtime"
    tag = f"{(args.policy or model_name)}_{mode}{'_guarded' if guard else '_noguarded'}_{args.candidates}"
    
    for i in range(args.seeds):
        seed = args.seed + i
        row = play_model(model_path, args.policy, use_model, policy_checkpoint, seed, args.duration, shield=guard, lockstep=args.lockstep, 
                        inflight=args.inflight, course_style=args.course_style, prompt=args.prompt,
                        candidates=args.candidates,
                        trace_path=(str(Path(args.trace) / f"seed{seed}.json") if args.trace else None))
        results.append(row)
        save_vector_cache(args.vector_cache)
        print(f"[{tag} seed={seed}] survived={row['survived']} deaths={row['deaths']} "
              f"best_score={row['best_score']} decisions={row['decisions']} "
              f"agreement={row['agreement_with_planner']} latency_p50={row['latency_ms_p50']}ms "
              f"model_p50={row['model_ms_p50']}ms errors={row['errors']} "
              f"emerg={row['emergency_saves']} arr={row['arrival_saves']} "
              f"enc_ms={row.get('encode_ms_p50', 0):.1f} head_ms={row.get('head_ms_p50', 0):.1f} "
              f"last_error={row['last_error']}", flush=True)
        
        if row['decisions'] == 0 or row['errors'] > 0:
            print(f"STOP: decisions={row['decisions']}, errors={row['errors']}, last_error={row['last_error']}")
            return 1
        
        summary = {
            "model": (args.policy or model_name), "endpoint": "SystemOne local",
            "checkpoint": policy_checkpoint, "candidates": args.candidates,
            "encoder_device": args.encoder_device, "head_device": args.head_device,
            "mode": mode, "shield": guard, "course_style": args.course_style, 
            "prompt": args.prompt, "duration_s": args.duration, "seeds": len(results),
            "survived": sum(r["survived"] for r in results), "deaths": sum(r["deaths"] for r in results),
            "mean_best_score": round(statistics.fmean(r["best_score"] for r in results), 1),
            "mean_decisions": round(statistics.fmean(r["decisions"] for r in results), 1),
            "mean_agreement_with_planner": round(statistics.fmean(r["agreement_with_planner"] or 0 for r in results), 3),
            "latency_ms_p50_median": statistics.median(r["latency_ms_p50"] or 0 for r in results),
            "model_ms_p50_median": statistics.median(r["model_ms_p50"] or 0 for r in results),
            "errors": sum(r["errors"] for r in results), 
            "answers_discarded": sum(r["answers_discarded"] for r in results),
            "shield_interventions": sum(r.get("shield_interventions", 0) + r.get("arrival_saves", 0) + r.get("emergency_saves", 0) for r in results),
            "emergency_saves": sum(r.get("emergency_saves", 0) for r in results),
            "arrival_saves": sum(r.get("arrival_saves", 0) for r in results),
            "encode_ms_p50_median": statistics.median([r.get("encode_ms_p50", 0) for r in results]),
            "head_ms_p50_median": statistics.median([r.get("head_ms_p50", 0) for r in results]),
            "inflight": 1 if args.lockstep else args.inflight
        }
    
    output_path = args.out or f"/home/praks/work/system-one/official_benchmark/results/{tag}.json"
    with open(output_path, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    
    # Print table header
    print()
    print(f"{'Policy':<15} {'Guard':<8} {'Survived':<12} {'Deaths':<8} {'Mean Score':<12} {'Mean Dec':<12} {'Emerg':<8} {'Arr':<8} {'Err':<6} {'Enc_ms':<10} {'Head_ms':<10}")
    print("-" * 110)
    
    survived = summary["survived"]
    enc_ms = summary.get("encode_ms_p50_median", 0)
    head_ms = summary.get("head_ms_p50_median", 0)
    print(f"{tag:<15} {str(guard):<8} {survived}/{args.seeds:<10} {summary['deaths']:<8} {summary['mean_best_score']:<12.1f} {summary['mean_decisions']:<12.1f} {summary['emergency_saves']:<8} {summary['arrival_saves']:<8} {summary['errors']:<6} {enc_ms:<10.1f} {head_ms:<10.1f}")
    
    print()
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.setswitchinterval(0.001)
    raise SystemExit(main())
