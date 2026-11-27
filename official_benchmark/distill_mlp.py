#!/usr/bin/env python3
"""Distill planner decisions into a tiny MLP."""

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, "/home/praks/work/system-one/official_benchmark/clm_reference/examples/t_rex")
from trex.brain import LocalBrain
from trex.course import StagedCourse
from trex.engine import FPS
from trex.pilot import Arena, Pilot
from trex.planner import Planner, snapshot


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def extract_features(snap):
    """Extract 10 numeric features from snapshot."""
    if snap is None:
        return np.zeros(10, dtype=np.float32)

    # Trex state: (y, velocity, jumping, ducking, speed_drop, reached_min_height, status)
    trex = getattr(snap, 'trex', (0, 0.0, False, False, False, False, 'run'))
    dino_y = trex[0]
    dino_velocity = trex[1]
    dino_is_jumping = 1.0 if trex[2] else 0.0
    dino_is_ducking = 1.0 if trex[3] else 0.0

    # Game state features
    game_speed = getattr(snap, 'speed', 0.0)
    trex_x = getattr(snap, 'trex_x', 0)

    # Obstacle features
    obstacles = getattr(snap, 'obstacles', ())
    if obstacles:
        next_obs = obstacles[0]
        next_obs_distance = next_obs.x - trex_x - 1  # First obstacle distance
        next_obs_type = 1.0 if next_obs.bird else 0.0  # 1 = bird, 0 = cactus
        next_obs_height = next_obs.height
        next_obs_width = next_obs.width
        next_obs_gap = 0  # Not available directly
    else:
        next_obs_distance = 999.0
        next_obs_type = 0.0
        next_obs_height = 0.0
        next_obs_width = 0.0
        next_obs_gap = 0.0

    # Held action
    held = getattr(snap, 'held', 'run')
    held_duck = 1.0 if held == 'duck' else 0.0

    # Playing state
    playing = getattr(snap, 'playing', True)

    features = np.array([
        dino_y,
        dino_velocity,
        dino_is_jumping,
        dino_is_ducking,
        game_speed,
        next_obs_distance,
        next_obs_type,
        next_obs_height,
        next_obs_width,
        held_duck,
    ], dtype=np.float32)

    return features


def step_1_inspect():
    """Inspect snapshot and planner output."""
    print("=" * 60)
    print("STEP 1: INSPECT SNAPSHOT AND PLANNER")
    print("=" * 60)

    from trex.engine import Game
    game = Game(seed=0)
    snap = snapshot(game, "run")

    print(f"\nSnapshot type: {type(snap)}")
    print(f"\nSnapshot fields and values:")
    if snap is None:
        print("  snap is None")
    else:
        for field in dir(snap):
            if not field.startswith('_'):
                value = getattr(snap, field, None)
                print(f"  {field}: {value}")

    planner = Planner()
    result = planner.plan(snap, (1, 1), (1, 1))

    print(f"\nPlanner.plan() return type: {type(result)}")
    print(f"Planner.plan() return value:")
    print(f"  best: {result.best}")
    print(f"  safe: {result.safe}")
    print(f"  airborne: {result.airborne}")
    print(f"  threat: {result.threat}")
    print(f"  ahead: {result.ahead}")
    print(f"  distance: {result.distance}")
    print(f"  eta_ms: {result.eta_ms}")
    print(f"  robust: {result.robust}")

    print(f"\nChosen features:")
    print(f"  1. dino_y (float)")
    print(f"  2. dino_velocity (float)")
    print(f"  3. dino_is_jumping (int)")
    print(f"  4. dino_is_ducking (int)")
    print(f"  5. game_speed (float)")
    print(f"  6. next_obs_distance (float)")
    print(f"  7. next_obs_type (int)")
    print(f"  8. next_obs_height (int)")
    print(f"  9. next_obs_width (int)")
    print(f"  10. held_duck (int)")

    return snap, result


def step_2_collect(num_seeds=50, duration=60.0):
    """Collect planner data for multiple seeds."""
    print("\n" + "=" * 60)
    print("STEP 2: COLLECT PLANNER DATA")
    print("=" * 60)

    all_samples = []

    for seed in range(num_seeds):
        print(f"  Collecting seed {seed}...", end=" ", flush=True)

        # Create game with planner policy
        class PlannerBrain(LocalBrain):
            def __init__(self):
                self.planner = Planner()
                self.inflight = 1
                self.name = "planner"
                self.model = "planner"
                self.detail = "planner"
                self.usd_per_token = 0.0
                self.backend = self.Backend(self)

            class Backend:
                def __init__(self, brain):
                    self.brain = brain

                def ask(self, state, questions):
                    snap = snapshot(self.brain.game, "run")
                    result = self.brain.planner.plan(snap, (1, 1), (1, 1))
                    action = result.best
                    probabilities = {"jump": 0.0, "duck": 0.0, "run": 0.0}
                    probabilities[action] = 1.0
                    return {"action": {"probabilities": probabilities}}, 0, 0

                def close(self):
                    pass

            backend = None

        brain = PlannerBrain()
        brain.backend = brain.Backend(brain)
        
        pilot = Pilot(brain, guarded=False, prompt="labeled", lockstep=None, seed=seed)
        arena = Arena([pilot], lockstep=None)

        try:
            arena.start()
            target_frames = int(duration * FPS)
            frame_count = 0

            while arena.frame < target_frames:
                steps = arena.advance()
                pilot.game.drain_events()

                # Capture snapshot and action for each step
                for _ in range(steps):
                    snap = snapshot(pilot.game, "run")
                    features = extract_features(snap)

                    # Get planner's action
                    planner_result = brain.planner.plan(snap, (1, 1), (1, 1))
                    planner_action = planner_result.best

                    all_samples.append({
                        'features': features,
                        'action': planner_action,
                        'seed': seed,
                        'snapshot': snap,
                        'frame': frame_count
                    })

                    frame_count += 1

        finally:
            pilot.close()

        print(f"done ({frame_count} frames)")

    # Count actions
    action_counts = {"jump": 0, "duck": 0, "run": 0}
    for sample in all_samples:
        action_counts[sample['action']] += 1

    print(f"\nTotal samples: {len(all_samples)}")
    print(f"Action counts:")
    for action, count in action_counts.items():
        print(f"  {action}: {count} ({count / len(all_samples) * 100:.1f}%)")

    # Save to pickle
    output_path = Path("/home/praks/work/system-one/official_benchmark/data/planner_data.pkl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'wb') as f:
        pickle.dump(all_samples, f)

    print(f"\nSaved to: {output_path}")

    return all_samples


def step_3_train(all_samples, train_seeds=range(40), val_seeds=range(40, 50)):
    """Train MLP on collected data."""
    print("\n" + "=" * 60)
    print("STEP 3: TRAIN MLP")
    print("=" * 60)

    # Filter and prepare data
    train_samples = [s for s in all_samples if s['seed'] in train_seeds]
    val_samples = [s for s in all_samples if s['seed'] in val_seeds]

    print(f"Training samples: {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")

    # Filter out duck samples (0 in training data) for binary classification (jump vs run)
    print(f"Using binary classification: jump vs run (duck dropped, 0 samples)")
    ACTIONS = ["jump", "run"]
    
    train_samples_binary = [s for s in train_samples if s['action'] in ACTIONS]
    val_samples_binary = [s for s in val_samples if s['action'] in ACTIONS]
    
    print(f"Training samples (binary): {len(train_samples_binary)}")
    print(f"Validation samples (binary): {len(val_samples_binary)}")

    # Extract features and labels (binary: jump=0, run=1)
    X_train = np.array([s['features'] for s in train_samples_binary], dtype=np.float32)
    y_train = np.array([ACTIONS.index(s['action']) for s in train_samples_binary], dtype=np.int64)

    X_val = np.array([s['features'] for s in val_samples_binary], dtype=np.float32)
    y_val = np.array([ACTIONS.index(s['action']) for s in val_samples_binary], dtype=np.int64)

    # Compute class weights for binary classification
    class_counts = np.bincount(y_train, minlength=2)
    class_weights = 1.0 / (class_counts + 1)
    class_weights = class_weights / class_weights.sum() * 2
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    print(f"Class weights (jump, run): {class_weights.tolist()}")

    # Create datasets and dataloaders
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    # Create model for binary classification
    model = MLP(input_dim=10, hidden_dim=64, output_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Training loop
    num_epochs = 50
    device = torch.device('cpu')

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0

            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()

                    _, predicted = torch.max(outputs, 1)
                    total += batch_y.size(0)
                    correct += (predicted == batch_y).sum().item()

            val_loss /= len(val_loader)
            val_acc = correct / total

            print(f"  Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}")

    # Final validation metrics
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Per-class accuracy (binary: jump=0, run=1)
    print("\nPer-class validation accuracy (jump vs run):")
    for i, action in enumerate(ACTIONS):
        mask = all_labels == i
        if mask.sum() > 0:
            acc = (all_preds[mask] == i).mean()
            print(f"  {action}: {acc:.4f} ({mask.sum()} samples)")
    
    # Overall accuracy
    overall_acc = (all_preds == all_labels).mean()
    print(f"  Overall: {overall_acc:.4f}")

    # Confusion matrix (binary)
    print("\nConfusion matrix (rows=true, cols=pred):")
    confusion = np.zeros((2, 2), dtype=np.int64)
    for true, pred in zip(all_labels, all_preds):
        confusion[true, pred] += 1

    print("            Pred")
    print(f"           {ACTIONS[0]:<6} {ACTIONS[1]:<6}")
    for i, action in enumerate(ACTIONS):
        row_str = f"{action:>6}  "
        for j in range(2):
            row_str += f"{confusion[i, j]:>6d}"
        print(row_str)

    # Save model
    output_path = Path("/home/praks/work/system-one/official_benchmark/models/mlp.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        'model_state_dict': model.state_dict(),
        'input_dim': 10,
        'hidden_dim': 64,
        'output_dim': 2,
        'actions': ACTIONS,
    }, output_path)

    print(f"\nSaved model to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Distill planner to MLP")
    parser.add_argument("--step", type=int, choices=[1, 2, 3], default=None,
                        help="Run specific step (1=inspect, 2=collect, 3=train)")
    args = parser.parse_args()

    if args.step == 1 or args.step is None:
        step_1_inspect()

    if args.step == 2 or args.step is None:
        samples = step_2_collect(num_seeds=50, duration=60.0)

        if args.step == 2:
            return

    if args.step == 3 or args.step is None:
        # Load data if not already loaded
        data_path = Path("/home/praks/work/system-one/official_benchmark/data/planner_data.pkl")
        if data_path.exists():
            with open(data_path, 'rb') as f:
                samples = pickle.load(f)
            print(f"Loaded {len(samples)} samples from {data_path}")
        else:
            samples = step_2_collect(num_seeds=10, duration=60.0)

        step_3_train(samples)


if __name__ == "__main__":
    sys.setswitchinterval(0.001)
    raise SystemExit(main())
