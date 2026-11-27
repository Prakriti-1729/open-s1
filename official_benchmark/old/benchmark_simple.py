#!/usr/bin/env python3
"""Benchmark System One model against T-Rex game - simplified version."""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/praks/work/system-one/official_benchmark/clm_reference/examples/t_rex")
from trex.brain import LocalBrain
from trex.course import StagedCourse
from trex.engine import FPS, FRAME_MS
from trex.pilot import Arena, Pilot
from trex.planner import snapshot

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


class SystemOneHeads(nn.Module):
    def __init__(self, input_dim=3840, width=1536, output_dim=512):
        super().__init__()
        self.state_head = ProjectionHead(input_dim, width, output_dim)
        self.action_head = ProjectionHead(input_dim, width, output_dim)
        self.logit_scale = nn.Parameter(torch.tensor(3.1857))

    def forward(self, states, actions):
        state_emb = self.state_head(states.float())
        action_emb = self.action_head(actions.float())
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (state_emb * action_emb).sum(-1, keepdim=True)


class SystemOneBrain(LocalBrain):
    """Brain using System One projection heads"""
    
    def __init__(self, checkpoint_path, device="cuda:0", **options):
        self.checkpoint_path = checkpoint_path
        self.device = device
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "clm" in checkpoint:
            clm_weights = checkpoint["clm"]
        else:
            clm_weights = checkpoint
        
        # Create heads (Gemma has 3840 dim, Qwen has 4096)
        self.state_head = ProjectionHead(3840, 1536, 512).to(device)
        self.action_head = ProjectionHead(3840, 1536, 512).to(device)
        
        # Load weights (handle both formats)
        if "clm" in checkpoint:
            # Format: clm: {logit_scale, state_head.input_layer.weight, ...}
            state_dict = {k.replace("state_head.", ""): v for k, v in clm_weights.items() if k.startswith("state_head.")}
            action_dict = {k.replace("action_head.", ""): v for k, v in clm_weights.items() if k.startswith("action_head.")}
        else:
            # Format: {state_head: {input_layer.weight, ...}, action_head: {...}, logit_scale: ...}
            state_dict = checkpoint["state_head"]
            action_dict = checkpoint["action_head"]
        
        self.state_head.load_state_dict(state_dict)
        self.action_head.load_state_dict(action_dict)
        
        logit_scale = clm_weights.get("logit_scale", torch.tensor(3.1857))
        self.logit_scale = float(torch.exp(logit_scale.clamp(max=100.0)))
        
        # Setup planner
        from trex.planner import Planner
        self.planner = Planner()
        self.inflight = 1
        
        self.backend = SystemOneBackend(self)
        
        self.name = "SystemOne"
        self.model = "systemone-latest"
        self.detail = f"{checkpoint_path}"
        self.usd_per_token = 0.0
        
        self.state_head.eval()
        self.action_head.eval()


class PolicyBrain(LocalBrain):
    """Brain that follows a fixed policy instead of learning."""
    
    def __init__(self, policy: str, **options):
        self.policy = policy
        self.inflight = 1
        
        from trex.planner import Planner
        self.planner = Planner()
        
        self.name = f"policy-{policy}"
        self.model = f"policy-{policy}"
        self.detail = f"Policy: {policy}"
        self.usd_per_token = 0.0
        
        self.state_head = None
        self.action_head = None
        self.logit_scale = 1.0
        self.backend = PolicyBackend(self)


class PolicyBackend:
    """Backend that implements policy-based decisions."""
    
    def __init__(self, brain):
        self.brain = brain
        self.name = f"policy-{brain.policy}"
        self.model = f"policy-{brain.policy}"
        self.detail = f"Policy: {brain.policy}"
        self.usd_per_token = 0.0
        self.inference_time_ms = 30.0
    
    def ask(self, state, questions):
        import torch
        
        # Get planner's recommendation
        from trex.planner import snapshot
        snap = state if isinstance(state, dict) else snapshot(self.brain.game, "run") if hasattr(self.brain, 'game') else None
        
        if self.brain.policy == "random":
            action = random.choice(["jump", "duck", "run"])
        elif self.brain.policy == "always_run":
            action = "run"
        elif self.brain.policy == "always_jump":
            action = "jump"
        elif self.brain.policy == "planner":
            # Use planner's best action
            action = self.brain.planner.plan(snap, (1, 1), (1, 1)).best if snap else "run"
        else:
            action = "run"
        
        # Build probabilities
        actions = ["jump", "duck", "run"]
        probabilities = {a: 0.0 for a in actions}
        probabilities[action] = 1.0
        
        return {"action": {"probabilities": probabilities}}, self.inference_time_ms, 0
    
    def close(self):
        pass


def create_brain(policy=None, model_path=None, device="cuda:0"):
    """Create either a SystemOneBrain or PolicyBrain based on policy."""
    if policy:
        return PolicyBrain(policy)
    return SystemOneBrain(model_path, device)


class SystemOneBackend:
    """Backend that uses System One projection heads with actual Gemma encoding"""
    
    def __init__(self, brain):
        self.brain = brain
        self.name = "SystemOne"
        self.model = "systemone-latest"
        self.detail = f"{brain.checkpoint_path}"
        self.usd_per_token = 0.0
        self.inference_time_ms = 30.0
        import torch
        from transformers import AutoTokenizer, Gemma4UnifiedModel
        
        MODEL_PATH = "/home/praks/.cache/huggingface/hub/models--google--gemma-4-12B/snapshots/1a2c7729392586f5ecddae8807ee2ef741eabb9a"
        
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        self.tokenizer.padding_side = "right"
        # Use GPU 1 since GPU 0 is busy with vLLM
        self.gemma_model = Gemma4UnifiedModel.from_pretrained(
            MODEL_PATH,
            dtype=torch.bfloat16,
            device_map="cuda:1",
            local_files_only=True,
            low_cpu_mem_usage=True
        )
        self.gemma_model.eval()
        self.gemma_model.requires_grad_(False)
    
    def encode_text(self, text: str) -> torch.Tensor:
        """Encode text to Gemma embedding."""
        import torch
        import torch.nn.functional as F
        
        # Tokenize on CPU
        tokens = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        
        # Move to GPU 1 for encoding
        tokens = {k: v.to("cuda:1") for k, v in tokens.items()}
        
        with torch.inference_mode():
            output = self.gemma_model(**tokens, use_cache=False)
            vector = output.last_hidden_state[:, -1, :].float()
        
        return F.normalize(vector, p=2, dim=-1).cpu()
    
    def ask(self, state, questions):
        import torch
        import numpy as np
        
        # Build state description from planner's state
        # The state contains: trex state tuple, trex_x, speed, obstacles, held, playing
        # Format it like the CLM benchmark does
        if isinstance(state, dict):
            # Handle dict state (from T-Rex planner)
            facts = f"Dino runner game. {state.get('situation', 'Game in progress.')}"
        else:
            # The state from snapshot() in planner is a Snapshot object
            facts = f"Dino runner game. {state}"
        
        # Encode the state using Gemma
        state_embedding = self.encode_text(facts)
        
        # Get action embeddings (use the same text descriptions for actions)
        actions = ["jump", "duck", "run"]
        action_texts = [
            "Dino runner game. Jump to avoid obstacles.",
            "Dino runner game. Duck to avoid high obstacles.", 
            "Dino runner game. Run to maintain speed."
        ]
        action_embeddings = torch.cat([self.encode_text(t) for t in action_texts], dim=0)
        
        # Score using our heads
        with torch.no_grad():
            z_state = self.brain.state_head(state_embedding.to(self.brain.device))
            z_actions = self.brain.action_head(action_embeddings.to(self.brain.device))
            scores = self.brain.logit_scale * (z_state * z_actions).sum(-1).squeeze()
            probs = torch.softmax(scores, dim=0)
        
        probabilities = {a: float(probs[i]) for i, a in enumerate(actions)}
        
        return {"action": {"probabilities": probabilities}}, self.inference_time_ms, 0
    
    def close(self):
        pass


def play_model(model_path, policy, seed: int, duration: float, *, shield: bool, lockstep: int | None, 
               inflight: int, course_style: str, prompt: str) -> dict:
    brain = create_brain(policy=policy, model_path=model_path, device="cuda:0")
    pilot = Pilot(brain, guarded=shield, prompt=prompt, lockstep=lockstep, seed=seed,
                  course=StagedCourse(seed) if course_style == "staged" else None)
    
    # Set up timing for policy brain
    if policy:
        typical = 30.0
        pilot.latency_frames = int(typical / FRAME_MS)
        pilot.typical_frames = typical
        pilot.interval_frames = max(1.0, typical)
        pilot.jitter_frames = max(1.0, typical + 1 - pilot.latency_frames)
    
    arena = Arena([pilot], lockstep=lockstep)
    try:
        if policy:
            samples = brain.backend.ask(snapshot(pilot.game, "run"), 
                                        {"action": {"type": "choice", "instructions": "test", 
                                                   "criteria": {"jump": "test", "duck": "test", "run": "test"}}})
        else:
            samples = brain.backend.ask(snapshot(pilot.game, "run"), 
                                        {"action": {"type": "choice", "instructions": "test", 
                                                   "criteria": {"jump": "test", "duck": "test", "run": "test"}}})
        typical = 30.0
        pilot.latency_frames = int(typical / FRAME_MS)
        pilot.typical_frames = typical
        pilot.interval_frames = max(1.0, typical)
        pilot.jitter_frames = max(1.0, typical + 1 - pilot.latency_frames)
        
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
    return {"seed": seed, "survived": game.deaths == 0, "deaths": game.deaths,
            "best_score": p["best_score"], "scores": p["scores"] + ([game.score] if not game.crashed else []),
            "decisions": p["decisions"], "agreement_with_planner": p["agreement_with_planner"],
            "latency_ms_p50": p["latency_ms_p50"], "latency_ms_p95": p["latency_ms_p95"], "model_ms_p50": p["model_ms_p50"],
            "answers_discarded": p["answers_discarded"], "errors": p["errors"], "last_error": p["last_error"],
            "best_effort_decisions": p["best_effort_decisions"], "shield_interventions": p["shield_interventions"],
            "arrival_saves": p["arrival_saves"], "emergency_saves": p["emergency_saves"],
            "input_tokens": p["input_tokens"], "game_seconds": round(arena.game_frames[0] / FPS, 1),
            "wall_seconds": report["seconds"], "host_stall_seconds_dropped": report["host_stall_seconds_dropped"],
            "model": p["model"], "endpoint": p["where"]}


def main():
    ap = argparse.ArgumentParser(description="Benchmark System One on T-Rex")
    ap.add_argument("--model", choices=("stage1", "stage3"), default=None)
    ap.add_argument("--policy", choices=("random", "always_run", "always_jump", "planner"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--no-shield", action="store_true")
    ap.add_argument("--lockstep", type=int, default=None)
    ap.add_argument("--inflight", type=int, default=6)
    ap.add_argument("--course-style", choices=("original", "staged"), default="original")
    ap.add_argument("--prompt", choices=("labeled", "guided"), default="labeled")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    
    # Check that exactly one of --model or --policy is provided
    if (args.model is None) == (args.policy is None):
        ap.error("Exactly one of --model or --policy must be specified")
    
    # Set up model path and name if using model
    model_path = None
    model_name = None
    if args.model:
        if args.model == "stage1":
            model_path = "/home/praks/work/system-one/stage1_head_training_3m_lr3e5/best.pt"
            model_name = "systemone-stage1"
        else:
            model_path = "/home/praks/work/system-one/stage3_head_training_now/best.pt"
            model_name = "systemone-stage3"
    
    results, summary = [], {}
    mode = f"lockstep{args.lockstep}" if args.lockstep else "realtime"
    shield = not args.no_shield
    tag = f"{(args.policy or model_name)}_{mode}{'' if shield else '_noshield'}"
    
    for i in range(args.seeds):
        seed = args.seed + i
        row = play_model(model_path, args.policy, seed, args.duration, shield=shield, lockstep=args.lockstep, 
                        inflight=args.inflight, course_style=args.course_style, prompt=args.prompt)
        results.append(row)
        print(f"[{tag} seed={seed}] survived={row['survived']} deaths={row['deaths']} "
              f"best_score={row['best_score']} decisions={row['decisions']} "
              f"agreement={row['agreement_with_planner']} latency_p50={row['latency_ms_p50']}ms "
              f"model_p50={row['model_ms_p50']}ms errors={row['errors']}", flush=True)
        
        summary = {
            "model": (args.policy or model_name), "endpoint": "SystemOne local",
            "mode": mode, "shield": shield, "course_style": args.course_style, 
            "prompt": args.prompt, "duration_s": args.duration, "seeds": len(results),
            "survived": sum(r["survived"] for r in results), "deaths": sum(r["deaths"] for r in results),
            "mean_best_score": round(statistics.fmean(r["best_score"] for r in results), 1),
            "mean_decisions": round(statistics.fmean(r["decisions"] for r in results), 1),
            "mean_agreement_with_planner": round(statistics.fmean(r["agreement_with_planner"] or 0 for r in results), 3),
            "latency_ms_p50_median": statistics.median(r["latency_ms_p50"] or 0 for r in results),
            "model_ms_p50_median": statistics.median(r["model_ms_p50"] or 0 for r in results),
            "errors": sum(r["errors"] for r in results), 
            "answers_discarded": sum(r["answers_discarded"] for r in results),
            "shield_interventions": sum(r["shield_interventions"] + r["arrival_saves"] + r["emergency_saves"] for r in results),
            "inflight": 1 if args.lockstep else args.inflight
        }
    
    output_path = args.out or f"/home/praks/work/system-one/official_benchmark/results/{tag}.json"
    with open(output_path, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    
    # Print table header
    print()
    print(f"{'Policy':<15} {'Survived':<12} {'Deaths':<8} {'Mean Score':<12} {'Mean Decisions':<15}")
    print("-" * 65)
    
    # Print summary row
    survived = summary["survived"]
    print(f"{tag:<15} {survived}/{args.seeds:<10} {summary['deaths']:<8} {summary['mean_best_score']:<12.1f} {summary['mean_decisions']:<15.1f}")
    
    print()
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.setswitchinterval(0.001)
    raise SystemExit(main())
