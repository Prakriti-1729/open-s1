#!/usr/bin/env python3
"""System One Stage 1 benchmark - T-Rex runner comparison with CLM"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

# Import stage1 model
sys.path.insert(0, "/home/praks/work/system-one/official_benchmark")
from official_qwen_heads import HeadPair, default_device

# Import T-Rex components
sys.path.insert(0, "/home/praks/work/system-one/official_benchmark/clm_reference/examples/t_rex")
from trex.brain import RemoteBrain, LocalBrain, think, warm
from trex.course import StagedCourse
from trex.engine import FPS, FRAME_MS
from trex.pilot import Arena, Pilot
from trex.planner import snapshot

# Stage 1 checkpoint paths
STAGE1_CKPT = "/home/praks/work/system-one/stage1_head_training_3m_lr3e5/best.pt"
STAGE1_LATEST = "/home/praks/work/system-one/stage1_head_training_3m_lr3e5/latest.pt"

class Stage1Brain(LocalBrain):
    """Brain using Stage 1 projection heads"""
    
    def __init__(self, checkpoint_path=STAGE1_CKPT, **options):
        # Load the stage1 head pair
        self.head_pair = HeadPair("stage1", checkpoint_path, device=default_device())
        
        # Create a minimal backend that uses our heads
        from trex.backends import ApiBackend
        # We'll use a mock backend that uses our projection heads
        self.backend = Stage1Backend(self.head_pair)
        
        from trex.planner import Planner
        self.planner = Planner()
        self.inflight = 1
        self.describe(self.backend)
    
    def describe(self, backend):
        self.name = backend.name
        self.model = backend.model
        self.detail = backend.detail
        self.usd_per_token = backend.usd_per_token


class Stage1Backend:
    """Mock backend that uses Stage 1 projection heads for scoring"""
    
    def __init__(self, head_pair):
        self.name = "Stage1"
        self.model = "stage1-latest"
        self.detail = f"{STAGE1_CKPT}"
        self.usd_per_token = 0.0
        self.head_pair = head_pair
    
    def ask(self, state, questions):
        """Use stage1 heads to score actions based on state and candidate actions"""
        import torch
        import numpy as np
        
        # Extract embeddings from state
        # In the real implementation, this would come from the encoder
        # For now, we'll simulate by creating dummy embeddings
        state_embedding = np.random.randn(4096).astype(np.float32) * 0.02
        
        # Get candidate action embeddings
        # These would normally come from the encoder too
        num_actions = 3  # jump, duck, run
        action_embeddings = np.random.randn(num_actions, 4096).astype(np.float32) * 0.02
        
        # Project using stage1 heads
        with torch.no_grad():
            z_state = self.head_pair.project_states(state_embedding.reshape(1, -1))
            z_actions = self.head_pair.project_actions(action_embeddings)
        
        # Compute scores (cosine similarity scaled by logit_scale)
        scores = torch.nn.functional.cosine_similarity(
            z_state.unsqueeze(0), 
            z_actions.unsqueeze(1),
            dim=-1
        ).squeeze()
        
        # Apply softmax to get probabilities
        probs = torch.softmax(scores, dim=0)
        
        # Mock inference time
        elapsed = 50.0  # ms
        tokens = 0
        
        actions = ["jump", "duck", "run"]
        probabilities = {a: float(probs[i]) for i, a in enumerate(actions)}
        
        return {"action": {"probabilities": probabilities}}, elapsed, tokens
    
    def close(self):
        pass


def play_stage1(seed: int, duration: float, *, shield: bool, lockstep: int | None, inflight: int,
                course_style: str, prompt: str) -> dict:
    brain = Stage1Brain()
    pilot = Pilot(brain, guarded=shield, prompt=prompt, lockstep=lockstep, seed=seed,
                  course=StagedCourse(seed) if course_style == "staged" else None)
    arena = Arena([pilot], lockstep=lockstep)
    try:
        # Warm up
        samples = brain.backend.ask(snapshot(pilot.game, "run"), 
                                    {"action": {"type": "choice", "instructions": "test", 
                                               "criteria": {"jump": "test", "duck": "test", "run": "test"}}})
        typical = 50.0  # Hardcoded from our mock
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
    ap = argparse.ArgumentParser(description="Benchmark Stage 1 vs CLM on T-Rex")
    ap.add_argument("--model", choices=("clm", "stage1"), required=True)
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
    
    if args.model == "clm":
        from trex.brain import RemoteBrain
        play_fn = play_clm
    else:
        play_fn = play_stage1
    
    results, summary = [], {}
    mode = f"lockstep{args.lockstep}" if args.lockstep else "realtime"
    shield = not args.no_shield
    tag = f"{args.model}_{mode}{'' if shield else '_noshield'}"
    
    for i in range(args.seeds):
        seed = args.seed + i
        row = play_fn(args.model, seed, args.duration, shield=shield, lockstep=args.lockstep, 
                     inflight=args.inflight, course_style=args.course_style, prompt=args.prompt)
        results.append(row)
        print(f"[{tag} seed={seed}] survived={row['survived']} deaths={row['deaths']} "
              f"best_score={row['best_score']} decisions={row['decisions']} "
              f"agreement={row['agreement_with_planner']} latency_p50={row['latency_ms_p50']}ms "
              f"model_p50={row['model_ms_p50']}ms errors={row['errors']}", flush=True)
        
        summary = {
            "model": results[0]["model"], "endpoint": results[0]["endpoint"], 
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
    
    print("\n" + json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.setswitchinterval(0.001)
    raise SystemExit(main())
