#!/usr/bin/env python3
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]  # repo root
sys.path.insert(0, str(ROOT / "official_benchmark/clm_reference/examples/t_rex"))
sys.path.insert(0, "official_benchmark")
from zeroshot_prompts import get_template_functions, load_stage3_checkpoint
from distill_mlp import MLP, extract_features

def load_planner_data():
    with open("official_benchmark/data/planner_data.pkl", "rb") as f:
        return pickle.load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    
    print("=" * 60)
    print("FINETUNE SYSTEM ONE HEADS")
    print("=" * 60)
    
    data = load_planner_data()
    train_samples = [s for s in data if s["seed"] in range(40)]
    val_samples = [s for s in data if s["seed"] in range(40, 50)]
    train_binary = [s for s in train_samples if s["action"] in ("jump", "run")]

    print("Training:", len(train_binary), "Validation:", len(val_samples))

    state_templates, action_templates = get_template_functions()
    state_templates = {"T2": state_templates["T2"], "T3": state_templates["T3"]}
    action_texts = action_templates["A2"]()

    brain = load_stage3_checkpoint()
    print("Stage 3 loaded")

    cache = {}

    jump_samples = [s for s in train_binary if s["action"] == "jump"]
    run_samples = [s for s in train_binary if s["action"] == "run"]

    train_sizes = [100, 1000, 10000, len(train_binary)]
    if args.limit:
        train_sizes = [min(s, args.limit) for s in train_sizes]

    results = {}

    for model_name in ["pretrained_T2", "pretrained_T3", "scratch_T2", "scratch_T3"]:
        pretrained = model_name.startswith("pretrained")
        template_name = model_name.split("_")[1]
        state_template = state_templates[template_name]

        print("Training:", model_name)

        for size in train_sizes:
            if size > len(train_binary):
                continue

            import random
            random.seed(42)
            n_per_class = size // 2
            balanced = random.sample(jump_samples, min(n_per_class, len(jump_samples))) + random.sample(run_samples, min(n_per_class, len(run_samples)))

            state_texts = [state_template(s["features"], s["snapshot"], "Game in progress.") for s in balanced]
            val_state_texts = [state_template(s["features"], s["snapshot"], "Game in progress.") for s in val_samples]

            print("Size", size, "encoding", len(state_texts), "+", len(val_state_texts), "texts")

            state_embeddings = []
            for text in state_texts:
                if text in cache:
                    state_embeddings.append(cache[text])
                else:
                    emb = brain.backend._encode_action_text_cached(text)
                    cache[text] = emb
                    state_embeddings.append(emb)
            state_embeddings = torch.cat(state_embeddings, dim=0)

            val_state_embeddings = []
            for text in val_state_texts:
                if text in cache:
                    val_state_embeddings.append(cache[text])
                else:
                    emb = brain.backend._encode_action_text_cached(text)
                    cache[text] = emb
                    val_state_embeddings.append(emb)
            val_state_embeddings = torch.cat(val_state_embeddings, dim=0)

            action_embeddings_list = []
            for action in ["jump", "run"]:
                text = action_texts[action]
                if text in cache:
                    action_embeddings_list.append(cache[text])
                else:
                    emb = brain.backend._encode_action_text_cached(text)
                    cache[text] = emb
                    action_embeddings_list.append(emb)
            action_embeddings = torch.cat(action_embeddings_list, dim=0)

            y_train = torch.tensor([1 if s["action"] == "run" else 0 for s in balanced], dtype=torch.long)
            y_val = torch.tensor([1 if s["action"] == "run" else 0 for s in val_samples], dtype=torch.long)

            class_counts = torch.bincount(y_train, minlength=2).float()
            class_weights = 1.0 / (class_counts + 1)
            class_weights = class_weights / class_weights.sum() * 2

            train_loader = DataLoader(TensorDataset(state_embeddings, y_train), batch_size=64, shuffle=True)
            val_loader = DataLoader(TensorDataset(val_state_embeddings, y_val), batch_size=64, shuffle=False)

            if pretrained:
                state_head, action_head, logit_scale = brain.state_head, brain.action_head, brain.logit_scale
            else:
                from zeroshot_prompts import SystemOneBrain
                sb = SystemOneBrain(str(ROOT / "stage3_head_training_now/best.pt"), device="cuda:0")
                state_head, action_head, logit_scale = sb.state_head, sb.action_head, sb.logit_scale

            state_head = state_head.to("cuda:0")
            action_head = action_head.to("cuda:0")

            optimizer = torch.optim.AdamW(list(state_head.parameters()) + list(action_head.parameters()), lr=1e-4)
            criterion = nn.CrossEntropyLoss(weight=class_weights.to("cuda:0"))

            best_val_acc = 0
            for epoch in range(100):
                state_head.train()
                for batch_X, batch_y in train_loader:
                    batch_X, batch_y = batch_X.to("cuda:0"), batch_y.to("cuda:0")
                    optimizer.zero_grad()
                    z_state = state_head(batch_X)
                    z_actions = action_head(action_embeddings.to("cuda:0"))
                    scores = logit_scale * torch.matmul(z_state, z_actions.t())
                    loss = criterion(scores, batch_y)
                    loss.backward()
                    optimizer.step()

                if (epoch + 1) % 10 == 0:
                    state_head.eval()
                    correct = 0
                    total = 0
                    with torch.no_grad():
                        for batch_X, batch_y in val_loader:
                            batch_X = batch_X.to("cuda:0")
                            z_state = state_head(batch_X)
                            z_actions = action_head(action_embeddings.to("cuda:0"))
                            scores = logit_scale * torch.matmul(z_state, z_actions.t())
                            _, pred = torch.max(scores, 1)
                            total += batch_y.size(0)
                            correct += (pred == batch_y.to("cuda:0")).sum().item()
                    val_acc = correct / total
                    print("Epoch", epoch+1, "Val Acc =", val_acc)

            state_head.eval()
            correct = 0
            class_correct = {"jump": 0, "run": 0}
            class_total = {"jump": 0, "run": 0}

            with torch.no_grad():
                for i, (state_emb, sample) in enumerate(zip(val_state_embeddings, val_samples)):
                    z_state = state_head(state_emb.unsqueeze(0).to("cuda:0"))
                    z_actions = action_head(action_embeddings.to("cuda:0"))
                    scores = logit_scale * torch.matmul(z_state, z_actions.t())
                    _, pred_idx = torch.max(scores, 1)
                    pred_action = ["jump", "run"][pred_idx.item()]
                    true_action = sample["action"]
                    class_total[true_action] += 1
                    if pred_action == true_action:
                        correct += 1
                        class_correct[true_action] += 1

            overall_acc = correct / len(val_samples)
            class_acc = {k: class_correct[k] / class_total[k] if class_total[k] > 0 else 0 for k in class_total}

            if model_name not in results:
                results[model_name] = {}
            results[model_name][size] = {"overall": overall_acc, "class": class_acc}

            print("Final:", "Overall =", round(overall_acc*100, 1), "Jump =", round(class_acc["jump"]*100, 1), "Run =", round(class_acc["run"]*100, 1))

    # MLP
    print("MLP training...")
    X_train = np.array([extract_features(s["snapshot"]) for s in train_binary], dtype=np.float32)
    y_train = np.array([1 if s["action"] == "run" else 0 for s in train_binary], dtype=np.int64)
    X_val = np.array([extract_features(s["snapshot"]) for s in val_samples], dtype=np.float32)
    y_val = np.array([1 if s["action"] == "run" else 0 for s in val_samples], dtype=np.int64)

    results["MLP"] = {}

    for size in train_sizes:
        if size > len(train_binary):
            continue

        random.seed(42)
        balanced_indices = random.sample(range(len(train_binary)), min(size, len(train_binary)))
        X_balanced = X_train[balanced_indices]
        y_balanced = y_train[balanced_indices]

        train_loader = DataLoader(TensorDataset(torch.tensor(X_balanced, dtype=torch.float32), torch.tensor(y_balanced, dtype=torch.long)), batch_size=64, shuffle=True)

        model = MLP(10, 64, 2).to("cuda:0")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        class_counts = torch.bincount(torch.tensor(y_balanced), minlength=2).float()
        class_weights = 1.0 / (class_counts + 1)
        class_weights = class_weights / class_weights.sum() * 2
        criterion = nn.CrossEntropyLoss(weight=class_weights.to("cuda:0"))

        for epoch in range(100):
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X.to("cuda:0"))
                loss = criterion(outputs, batch_y.to("cuda:0"))
                loss.backward()
                optimizer.step()

        model.eval()
        correct = 0
        class_correct = {"jump": 0, "run": 0}
        class_total = {"jump": 0, "run": 0}

        with torch.no_grad():
            outputs = model(torch.tensor(X_val, dtype=torch.float32).to("cuda:0"))
            _, pred = torch.max(outputs, 1)
            for true, p in zip(y_val, pred.cpu().numpy()):
                key = "jump" if true == 0 else "run"
                class_total[key] += 1
                if true == p:
                    correct += 1
                    class_correct[key] += 1

        overall_acc = correct / len(y_val)
        class_acc = {k: class_correct[k] / class_total[k] if class_total[k] > 0 else 0 for k in class_total}

        results["MLP"][size] = {"overall": overall_acc, "class": class_acc}

        print("MLP Size", size, "Overall =", round(overall_acc*100, 1), "Jump =", round(class_acc["jump"]*100, 1), "Run =", round(class_acc["run"]*100, 1))

    print("FINAL RESULTS")
    print("=" * 60)
    print("Model         Size       Overall     Jump      Run")
    print("-" * 60)

    for model_name in ["pretrained_T2", "pretrained_T3", "scratch_T2", "scratch_T3", "MLP"]:
        for size in train_sizes:
            if size in results[model_name]:
                r = results[model_name][size]
                print(model_name, size, round(r["overall"]*100, 1), round(r["class"]["jump"]*100, 1), round(r["class"]["run"]*100, 1))

    print("-" * 60)

if __name__ == "__main__":
    sys.setswitchinterval(0.001)
    raise SystemExit(main())
