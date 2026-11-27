#!/usr/bin/env python3
"""Zero-shot testing of Stage 3 with better text templates."""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/praks/work/system-one/official_benchmark/clm_reference/examples/t_rex")
from trex.engine import FPS
from trex.planner import snapshot

# Import the encoder from benchmark_honest.py
sys.path.insert(0, "/home/praks/work/system-one/official_benchmark")
from benchmark_honest import SystemOneBrain, SystemOneBackend


def get_template_functions():
    """Return 4 state-text templates and 2 action-text sets."""
    
    # State templates
    def T1(state, snap, situation):
        """Current benchmark text."""
        return f"Dino runner game. {situation}"
    
    def T2(state, snap, situation):
        """Adds numbers: obstacle type, distance in px, height, game speed."""
        obstacles = getattr(snap, 'obstacles', ())
        next_obs = obstacles[0] if obstacles else None
        obs_type = 1 if next_obs and next_obs.bird else 0 if next_obs else -1
        obs_dist = next_obs.x - snap.trex_x - 1 if next_obs else 999
        obs_height = next_obs.height if next_obs else 0
        speed = getattr(snap, 'speed', 0)
        return f"Dino runner game. Speed {speed}. Obstacle type {obs_type}, distance {obs_dist}px, height {obs_height}. {situation}"
    
    def T3(state, snap, situation):
        """Adds a distance bucket in words: far / approaching / close / imminent."""
        obstacles = getattr(snap, 'obstacles', ())
        next_obs = obstacles[0] if obstacles else None
        if next_obs:
            dist = next_obs.x - snap.trex_x - 1
            if dist > 800:
                bucket = "far"
            elif dist > 400:
                bucket = "approaching"
            elif dist > 200:
                bucket = "close"
            else:
                bucket = "imminent"
        else:
            bucket = "far"
        return f"Dino runner game. Obstacle is {bucket}. {situation}"
    
    def T4(state, snap, situation):
        """Same facts as T3, formatted like the Stage 3 training data."""
        obstacles = getattr(snap, 'obstacles', ())
        next_obs = obstacles[0] if obstacles else None
        
        dino_y = snap.trex[0]
        dino_jumping = snap.trex[2]
        dino_ducking = snap.trex[3]
        speed = getattr(snap, 'speed', 0)
        
        if next_obs:
            obs_dist = next_obs.x - snap.trex_x - 1
            obs_type = "bird" if next_obs.bird else "cactus"
            obs_height = next_obs.height
            obs_text = f"next obstacle is a {obs_type} at {obs_dist}px, height {obs_height}"
        else:
            obs_text = "no obstacles ahead"
        
        return f"Dino runner game. Speed: {speed}. Dino y: {dino_y}, jumping: {dino_jumping}, ducking: {dino_ducking}. {obs_text}. {situation}"
    
    state_templates = {"T1": T1, "T2": T2, "T3": T3, "T4": T4}
    
    # Action templates
    def A1():
        """Current benchmark action texts."""
        return {
            "jump": "Dino runner game. Jump to avoid obstacles.",
            "duck": "Dino runner game. Duck to avoid high obstacles.",
            "run": "Dino runner game. Run to maintain speed."
        }
    
    def A2():
        """Action texts written in the training data's style."""
        return {
            "jump": "Press jump to avoid the next obstacle.",
            "duck": "Press duck to avoid a high obstacle.",
            "run": "Press run to continue moving forward."
        }
    
    action_templates = {"A1": A1, "A2": A2}
    
    return state_templates, action_templates


def load_stage3_checkpoint():
    """Load Stage 3 checkpoint and setup encoder."""
    checkpoint_path = "/home/praks/work/system-one/stage3_head_training_now/best.pt"
    device = "cuda:0"
    
    # Create brain to load checkpoint
    brain = SystemOneBrain(checkpoint_path, device=device)
    
    return brain


def load_planner_data():
    """Load planner data from pickle file."""
    data_path = Path("/home/praks/work/system-one/official_benchmark/data/planner_data.pkl")
    
    if not data_path.exists():
        print(f"Error: Data file not found at {data_path}")
        print("Run distill_mlp.py --step 2 first to generate the data.")
        sys.exit(1)
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    return data


def select_critical_frames(data, val_seeds=range(40, 50), limit=None):
    """Select critical frames (jump/duck) plus equal random run frames."""
    val_samples = [s for s in data if s['seed'] in val_seeds]
    
    # Separate critical (jump/duck) and run frames
    critical = [s for s in val_samples if s['action'] in ('jump', 'duck')]
    run = [s for s in val_samples if s['action'] == 'run']
    
    # Take equal number of run frames as critical
    num_critical = len(critical)
    import random
    random.seed(42)  # Reproducible
    run_subset = random.sample(run, min(num_critical, len(run)))
    
    result = critical + run_subset
    
    if limit is not None:
        random.seed(42)
        result = random.sample(result, min(limit, len(result)))
    
    return result


def score_binary_combination(state_text, action_texts, brain, cache):
    """Score state against jump vs run (binary) and return top action."""
    # Encode state
    state_emb = encode_text_cached(state_text, brain.backend, cache)
    
    # Only encode jump and run
    ACTIONS_BINARY = ["jump", "run"]
    action_embs = []
    for action in ACTIONS_BINARY:
        action_text = action_texts[action]
        action_emb = encode_text_cached(action_text, brain.backend, cache)
        action_embs.append(action_emb)
    
    action_embeddings = torch.cat(action_embs, dim=0)
    
    # Score
    with torch.no_grad():
        z_state = brain.state_head(state_emb.to(brain.device))
        z_actions = brain.action_head(action_embeddings.to(brain.device))
        scores = brain.logit_scale * (z_state * z_actions).sum(-1).squeeze()
        probs = F.softmax(scores, dim=0)
    
    # Get predicted action
    _, predicted_idx = torch.max(probs, 0)
    predicted_action = ACTIONS_BINARY[predicted_idx.item()]
    
    return predicted_action, probs.cpu().numpy()


def encode_text_cached(text, backend, cache):
    """Encode text and cache the result."""
    if text in cache:
        return cache[text]
    
    emb = backend._encode_action_text_cached(text)
    cache[text] = emb
    return emb


def score_combination(state_text, action_texts, brain, cache):
    """Score state against all actions and return top action."""
    # Encode state
    state_emb = encode_text_cached(state_text, brain.backend, cache)
    
    # Encode actions
    action_embs = []
    for action in ["jump", "duck", "run"]:
        action_text = action_texts[action]
        action_emb = encode_text_cached(action_text, brain.backend, cache)
        action_embs.append(action_emb)
    
    action_embeddings = torch.cat(action_embs, dim=0)
    
    # Score
    with torch.no_grad():
        z_state = brain.state_head(state_emb.to(brain.device))
        z_actions = brain.action_head(action_embeddings.to(brain.device))
        scores = brain.logit_scale * (z_state * z_actions).sum(-1).squeeze()
        probs = F.softmax(scores, dim=0)
    
    # Get predicted action
    _, predicted_idx = torch.max(probs, 0)
    predicted_action = ["jump", "duck", "run"][predicted_idx.item()]
    
    return predicted_action, probs.cpu().numpy()


def evaluate_all_combinations(data, brain, state_templates, action_templates, cache, limit=None):
    """Evaluate all 8 combinations on critical frames."""
    critical_frames = select_critical_frames(data, limit=limit)
    
    results = {}
    
    for state_name, state_template in state_templates.items():
        for action_name, action_func in action_templates.items():
            action_texts = action_func()
            combo_name = f"{state_name}_{action_name}"
            
            correct = 0
            class_correct = {"jump": 0, "duck": 0, "run": 0}
            class_total = {"jump": 0, "duck": 0, "run": 0}
            
            for frame in critical_frames:
                snap = frame['snapshot']
                features = frame['features']
                true_action = frame['action']
                
                # Extract situation for the template
                situation = "Game in progress."
                
                # Generate state text
                state_text = state_template(features, snap, situation)
                
                # Score
                predicted_action, _ = score_binary_combination(state_text, action_texts, brain, cache)
                
                # Count (binary: jump vs run only)
                if true_action in ["jump", "run"]:
                    class_total[true_action] += 1
                    if predicted_action == true_action:
                        correct += 1
                        class_correct[true_action] += 1
            
            overall_acc = correct / len(critical_frames) if critical_frames else 0
            
            # For binary (jump vs run), add duck if present
            if class_total.get("duck", 0) > 0:
                class_acc = {k: class_correct[k] / class_total[k] if class_total[k] > 0 else 0 for k in class_total}
            else:
                # Binary: only jump and run
                class_acc = {
                    "jump": class_correct.get("jump", 0) / max(class_total.get("jump", 1), 1),
                    "run": class_correct.get("run", 0) / max(class_total.get("run", 1), 1),
                }
            
            results[combo_name] = {
                'overall': overall_acc,
                'class': class_acc,
                'correct': correct,
                'total': len(critical_frames)
            }
            
            # Progress print
            print(f"  {combo_name}: {overall_acc*100:.1f}% overall, jump={class_acc.get('jump',0)*100:.1f}%, run={class_acc.get('run',0)*100:.1f}%")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Zero-shot Stage 3 with text templates")
    parser.add_argument("--verbose", action="store_true", help="Print detailed results")
    parser.add_argument("--limit", type=int, default=None, help="Use only N critical frames")
    args = parser.parse_args()
    
    print("=" * 60)
    print("STEP 1: Print Stage 3 Training Data Examples")
    print("=" * 60)
    
    print("\nStage 3 training data path: /home/praks/work/system-one/stage3_agent_cache/")
    print("Note: Data stored as 3840-dim embeddings (not raw text)")
    
    # Load a sample chunk to show structure
    data_path = Path("/home/praks/work/system-one/stage3_agent_cache/chunk_000000.pt")
    with open(data_path, 'rb') as f:
        buffer = __import__('io').BytesIO(f.read())
    chunk = torch.load(buffer, map_location="cpu")
    
    print(f"\nData keys: {list(chunk.keys())}")
    print(f"Sample count: {len(chunk['state'])}")
    print(f"Embedding dimension: {chunk['state'].shape[1]}")
    
    print("\nFirst 3 samples (embeddings):")
    for i in range(min(3, len(chunk['state']))):
        state_emb = chunk['state'][i]
        action_emb = chunk['action'][i]
        print(f"  Sample {i+1}: state emb shape={state_emb.shape}, action emb shape={action_emb.shape}")
    
    # Get training data from checkpoint
    checkpoint_path = "/home/praks/work/system-one/stage3_head_training_now/best.pt"
    with open(checkpoint_path, 'rb') as f:
        buffer = __import__('io').BytesIO(f.read())
    checkpoint = torch.load(buffer, map_location="cpu")
    
    print(f"\nCheckpoint keys: {list(checkpoint.keys())}")
    print(f"History keys: {checkpoint.get('history', {}).keys()}")
    
    print("\n" + "=" * 60)
    print("STEP 2-3: Evaluate Text Templates")
    print("=" * 60)
    
    # Load planner data
    print("\nLoading planner data...")
    data = load_planner_data()
    print(f"Loaded {len(data)} samples")
    
    # Load Stage 3 checkpoint
    print("\nLoading Stage 3 checkpoint...")
    brain = load_stage3_checkpoint()
    print("Stage 3 loaded successfully")
    
    # Get template functions
    state_templates, action_templates = get_template_functions()
    
    # Create text cache
    cache = {}
    
    # Evaluate all combinations
    print("\nEvaluating all 8 combinations...")
    print("Progress (per combination):")
    results = evaluate_all_combinations(data, brain, state_templates, action_templates, cache, limit=args.limit)
    
    # Print results
    print("\n" + "-" * 60)
    print("RESULTS (Accuracy)")
    print("-" * 60)
    print(f"{'Template':<12} {'Overall':>10} {'Jump':>8} {'Run':>8} {'Correct':>8} {'Total':>8}")
    print("-" * 55)
    
    for combo_name in ["T1_A1", "T1_A2", "T2_A1", "T2_A2", "T3_A1", "T3_A2", "T4_A1", "T4_A2"]:
        r = results[combo_name]
        jump_acc = r['class'].get('jump', 0) * 100
        run_acc = r['class'].get('run', 0) * 100
        print(f"{combo_name:<12} {r['overall']*100:>9.1f}% {jump_acc:>7.1f}% {run_acc:>7.1f}% {r['correct']:>8} {r['total']:>8}")
    
    print("-" * 60)
    
    # Print chance baseline (binary = 50%)
    num_critical = sum(r['total'] for r in results.values())
    chance = 1/2 * 100
    print(f"\nChance baseline (binary jump vs run): {chance:.1f}%")
    
    # Save text cache
    cache_path = Path("/home/praks/work/system-one/official_benchmark/data/text_cache.pt")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    print(f"\nText cache saved to: {cache_path}")
    
    # Save results
    results_path = Path("/home/praks/work/system-one/official_benchmark/results/zeroshot_results.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {results_path}")
    
    # Print template functions for import
    print("\n" + "=" * 60)
    print("TEMPLATE FUNCTIONS (for import)")
    print("=" * 60)
    print("\nThese functions are defined in zeroshot_prompts.py:")
    print("  - T1, T2, T3, T4: state text templates")
    print("  - A1, A2: action text generators")
    print("  - get_template_functions(): returns all templates")


if __name__ == "__main__":
    sys.setswitchinterval(0.001)
    raise SystemExit(main())
