import json

import torch
from torch import nn
from torch.nn import functional as F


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


class Heads(nn.Module):
    def __init__(self, weights):
        super().__init__()
        for name in ("state_head", "action_head"):
            width, input_dim = weights[f"{name}.input_layer.weight"].shape
            output_dim, _ = weights[f"{name}.output_layer.weight"].shape
            setattr(self, name, ProjectionHead(input_dim, width, output_dim))
        self.logit_scale = nn.Parameter(torch.empty_like(weights["logit_scale"]))
        self.load_state_dict(weights)
        self.eval()


class GemmaTerminal:
    def __init__(self, config, commands):
        from transformers import AutoTokenizer, Gemma4UnifiedModel

        self.device = torch.device(config["device"])
        weights = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)["clm"]
        self.heads = Heads(weights)
        self.state_tokens = config["state_tokens"]
        self.action_tokens = config["action_tokens"]
        self.tokenizer = AutoTokenizer.from_pretrained(config["backbone"], local_files_only=True)
        self.tokenizer.padding_side = "right"
        self.model = Gemma4UnifiedModel.from_pretrained(
            config["backbone"],
            dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            device_map=str(self.device),
            local_files_only=True,
        ).eval()
        width = self.model.config.text_config.hidden_size
        if any(head.input_layer.in_features != width for head in
               (self.heads.state_head, self.heads.action_head)):
            raise ValueError("Checkpoint input dimensions do not match the configured backbone.")
        with torch.inference_mode():
            actions = [self.action_text(command) for command in commands]
            self.actions = self.heads.action_head(self.encode(actions, self.action_tokens, "right"))

    @staticmethod
    def action_text(command):
        return json.dumps(
            [{"tool": "terminal", "arguments": {"command": command}}],
            ensure_ascii=False,
            sort_keys=True,
        )

    def encode(self, texts, max_length, truncation_side):
        self.tokenizer.truncation_side = truncation_side
        vectors = []
        for start in range(0, len(texts), 4):
            inputs = self.tokenizer(
                texts[start:start + 4], padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**inputs, use_cache=False).last_hidden_state
            last = inputs.attention_mask.sum(dim=1) - 1
            rows = torch.arange(len(last), device=self.device)
            vectors.append(F.normalize(hidden[rows, last].float(), dim=-1).cpu().half())
        return torch.cat(vectors)

    @torch.inference_mode()
    def score(self, task, output, previous_command):
        history = []
        if previous_command:
            history.append(f"Agent action: {self.action_text(previous_command)}")
        if output:
            observation = json.dumps({"results": [{"content": output}]}, ensure_ascii=False)
            history.append(f"Tool result: {observation[:3000]}")
        history_text = "\n".join(history)
        state = (
            f"Previous actions and observations:\n{history_text}\n\n"
            f"Task:\n{task[:8000]}\n\nChoose the next tool action."
        )
        state_vector = self.heads.state_head(self.encode([state], self.state_tokens, "left"))
        scale = self.heads.logit_scale.exp().clamp(max=100.0)
        return (scale * (state_vector @ self.actions.T))[0].tolist()
