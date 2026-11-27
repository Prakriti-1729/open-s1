#!/usr/bin/env python3
"""Stage 3 training script for System-One agent-style training."""

import os
import sys
import json
import random
import argparse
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
    def __init__(self, input_dim, width=1536, output_dim=512):
        super().__init__()
        self.state_head = ProjectionHead(input_dim, width, output_dim)
        self.action_head = ProjectionHead(input_dim, width, output_dim)
        self.logit_scale = nn.Parameter(torch.tensor(3.1857))

    def forward(self, states, actions):
        state_emb = self.state_head(states.float())
        action_emb = self.action_head(actions.float())
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (state_emb * action_emb).sum(-1, keepdim=True)

    def score(self, states, actions):
        return self(states, actions)


def load_projection_weights(checkpoint_path):
    """Load projection head weights from a checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    
    if "clm" in checkpoint:
        clm_weights = checkpoint["clm"]
    elif "state_head" in checkpoint:
        clm_weights = checkpoint
    else:
        raise KeyError(f"Unknown checkpoint format. Keys: {list(checkpoint.keys())}")
    
    state_head = ProjectionHead(input_dim=3840, width=1536, output_dim=512)
    action_head = ProjectionHead(input_dim=3840, width=1536, output_dim=512)
    
    state_dict = {}
    for name, param in state_head.state_dict().items():
        key = f"state_head.{name}"
        if key in clm_weights:
            state_dict[name] = clm_weights[key]
    state_head.load_state_dict(state_dict)
    
    action_dict = {}
    for name, param in action_head.state_dict().items():
        key = f"action_head.{name}"
        if key in clm_weights:
            action_dict[name] = clm_weights[key]
    action_head.load_state_dict(action_dict)
    
    logit_scale = clm_weights.get("logit_scale", torch.tensor(3.1857))
    epoch = checkpoint.get("epoch", 0)
    
    return state_head, action_head, logit_scale, epoch


def load_stage3_data(cache_dir, validation=False):
    """Load stage3 data (trajectory-based)."""
    states, actions, trajectory_ids = [], [], []
    
    cache_path = Path(cache_dir)
    files = sorted(cache_path.glob("*.pt"))
    
    for fpath in files:
        data = torch.load(fpath, map_location="cpu")
        
        keep = torch.as_tensor(data["validation"], dtype=torch.bool)
        keep = keep if validation else ~keep
        
        indices = torch.where(keep)[0].tolist()
        
        states.append(data["state"][indices])
        actions.append(data["action"][indices])
        trajectory_ids.extend([data["trajectory_ids"][i] for i in indices])
    
    return (
        torch.cat(states),
        torch.cat(actions),
        trajectory_ids,
    )


def stage3_training_loss(states, actions, clm, device, traj_ids):
    """Compute training loss for agent-style training."""
    batch_size = states.shape[0]
    
    state_emb = clm.state_head(states.float())
    action_emb = clm.action_head(actions.float())
    
    scale = clm.logit_scale.exp().clamp(max=100.0)
    
    scores = scale * (state_emb @ action_emb.T)
    
    same_trajectory = torch.tensor(
        [
            [traj_ids[i] == traj_ids[j] and i != j for j in range(batch_size)]
            for i in range(batch_size)
        ],
        device=device,
        dtype=torch.bool,
    )
    scores = scores.masked_fill(same_trajectory, -torch.inf)
    
    targets = torch.arange(batch_size, device=device)
    
    loss_i = F.cross_entropy(scores, targets)
    loss_j = F.cross_entropy(scores.T, targets)
    
    return (loss_i + loss_j) / 2


def compute_accuracy(states, actions, clm, device, traj_ids):
    """Compute validation accuracy."""
    batch_size = states.shape[0]
    
    state_emb = clm.state_head(states.float())
    action_emb = clm.action_head(actions.float())
    
    scale = clm.logit_scale.exp().clamp(max=100.0)
    
    scores = scale * (state_emb @ action_emb.T)
    
    same_trajectory = torch.tensor(
        [
            [traj_ids[i] == traj_ids[j] and i != j for j in range(batch_size)]
            for i in range(batch_size)
        ],
        device=device,
        dtype=torch.bool,
    )
    scores = scores.masked_fill(same_trajectory, -torch.inf)
    
    correct = (scores.argmax(dim=1) == torch.arange(batch_size, device=device)).float().mean()
    
    return correct.item()


def train_stage3(
    stage3_cache_dir,
    state_head,
    action_head,
    logit_scale,
    lr=1e-4,
    batch_size=16,
    epochs=50,
    device="cuda:0",
    checkpoint_dir="stage3_head_training",
    resume_epoch=0,
    resume_step=0,
):
    """Train stage 3 projection heads with agent-style data."""
    
    print("Loading Stage 3 data...")
    train_states, train_actions, train_traj_ids = load_stage3_data(stage3_cache_dir, validation=False)
    val_states, val_actions, val_traj_ids = load_stage3_data(stage3_cache_dir, validation=True)
    
    print(f"Training samples: {len(train_states)}")
    print(f"Validation samples: {len(val_states)}")
    
    clm = GemmaCLMHeads(3840).to(device)
    clm.state_head.load_state_dict(state_head.state_dict())
    clm.action_head.load_state_dict(action_head.state_dict())
    clm.logit_scale.data = logit_scale.data
    
    optimizer = torch.optim.AdamW(
        clm.parameters(),
        lr=lr,
        weight_decay=0.0,
    )
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }
    
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {lr}")
    print(f"Epochs: {epochs}")
    print()
    
    global_step = resume_step
    best_val_loss = float("inf")
    
    for epoch in range(resume_epoch + 1, resume_epoch + epochs + 1):
        print(f"Epoch {epoch} starting...")
        
        perm = torch.randperm(len(train_states))
        train_states = train_states[perm]
        train_actions = train_actions[perm]
        train_traj_ids = [train_traj_ids[i] for i in perm.tolist()]
        
        clm.train()
        total_loss = 0
        total_acc = 0
        num_batches = 0
        
        for i in range(0, len(train_states), batch_size):
            batch_states = train_states[i:i+batch_size].to(device)
            batch_actions = train_actions[i:i+batch_size].to(device)
            batch_traj_ids = train_traj_ids[i:i+batch_size]
            
            optimizer.zero_grad(set_to_none=True)
            loss = stage3_training_loss(batch_states, batch_actions, clm, device, batch_traj_ids)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_acc += compute_accuracy(batch_states, batch_actions, clm, device, batch_traj_ids)
            num_batches += 1
            
            if num_batches % 50 == 0:
                print(f"  Batch {num_batches}, loss={loss.item():.4f}")
            
            global_step += 1
        
        train_loss = total_loss / num_batches
        train_acc = total_acc / num_batches
        
        clm.eval()
        with torch.no_grad():
            val_states_device = val_states.to(device)
            val_actions_device = val_actions.to(device)
            
            val_loss = stage3_training_loss(val_states_device, val_actions_device, clm, device, val_traj_ids).item()
            val_acc = compute_accuracy(val_states_device, val_actions_device, clm, device, val_traj_ids)
        
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["validation_loss"].append(val_loss)
        history["validation_accuracy"].append(val_acc)
        
        print(f"Epoch {epoch:3d} | train_loss={train_loss:.4f} | train_acc={train_acc:.3f} | val_loss={val_loss:.4f} | val_acc={val_acc:.3f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "state_head": clm.state_head.state_dict(),
                "action_head": clm.action_head.state_dict(),
                "logit_scale": clm.logit_scale,
                "epoch": epoch,
                "history": history,
            }, os.path.join(checkpoint_dir, "best.pt"))
            print(f"  -> Saved best checkpoint (val_loss={val_loss:.4f})")
        
        torch.save({
            "state_head": clm.state_head.state_dict(),
            "action_head": clm.action_head.state_dict(),
            "logit_scale": clm.logit_scale,
            "epoch": epoch,
            "history": history,
        }, os.path.join(checkpoint_dir, "latest.pt"))


def main():
    parser = argparse.ArgumentParser(description="Train Stage 3 projection heads")
    parser.add_argument(
        "--stage3-cache",
        type=str,
        default="stage3_agent_cache",
        help="Directory containing stage3 cache",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="stage1_head_training_3m_lr3e5/best.pt",
        help="Checkpoint to initialize from",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of epochs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to train on",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="stage3_head_training",
        help="Output directory for checkpoints",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Stage 3 Training (Agent-style)")
    print("=" * 60)
    print()
    
    print("Loading initialization checkpoint...")
    state_head, action_head, logit_scale, start_epoch = load_projection_weights(
        args.checkpoint
    )
    print(f"Initialized from epoch {start_epoch}")
    print()
    
    print("Starting training...")
    print()
    
    train_stage3(
        stage3_cache_dir=args.stage3_cache,
        state_head=state_head,
        action_head=action_head,
        logit_scale=logit_scale,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        device=args.device,
        checkpoint_dir=args.output_dir,
        resume_epoch=start_epoch,
        resume_step=0,
    )


if __name__ == "__main__":
    main()
