#!/usr/bin/env python3
"""DeepSWE best-of-4 on CLM's published Qwen3-8B step embeddings (tarsur385/deepswe-prm-embeddings-8k).

Same rule as CLM's evaluation/bon_eval.py: step score = cosine(state_head(s), action_head(a)), trajectory
score = mean of the final 12 step scores, exact expectation over uniform 4-subsets with uniform tie-breaking,
on the 38 held-out tasks of Contrastive-LM/deepswe-clm-heads-8k. Scores two heads: CLM's DeepSWE fine-tuned
head (should reproduce 31/38 = 81.6%) and the base CLM-v0.1-8B head (zero-shot). Gemma can't run here: only
Qwen3-8B embeddings are published, not the trajectory text.
"""
import glob, json, math, sys
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]  # repo root
sys.path.insert(0, str(ROOT / "official_benchmark"))
import official_qwen_heads as official  # noqa: E402

HUB = Path.home() / ".cache/huggingface/hub"
FT = glob.glob(str(HUB / "models--Contrastive-LM--deepswe-clm-heads-8k/snapshots/*/best_head.pt"))[0]
HELDOUT = json.load(open(glob.glob(str(HUB / "models--Contrastive-LM--deepswe-clm-heads-8k/snapshots/*/heldout_tasks.json"))[0]))
HELDOUT = set(HELDOUT if isinstance(HELDOUT, list) else HELDOUT.get("tasks", HELDOUT.get("heldout_tasks")))
from hub import qwen_reference  # noqa: E402
BASE = qwen_reference()["head_path"]


def heads(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck.get("cfg", {})
    kw = dict(width=c.get("width", 1536), depth=c.get("depth", 3), proj=c.get("projection_dim", 512),
              activation=c.get("activation", "gelu"), layernorm=c.get("layernorm", True),
              residual=c.get("residual", False), hidden=c.get("hidden_size", 4096))
    out = []
    for k in ("state_head", "action_head"):
        h = official.make_head(**kw); h.load_state_dict(ck[k]); out.append(h.eval().to(dev))
    return out


def best_of_n(cands, n):
    blocks = defaultdict(list)
    for s, r in cands:
        blocks[s].append(r)
    C = lambda k: math.comb(k, n) if k >= n else 0
    den, sel, lower = C(len(cands)), 0.0, 0
    for _, rs in sorted(blocks.items()):
        sel += (C(lower + len(rs)) - C(lower)) / den * sum(rs) / len(rs)
        lower += len(rs)
    passed = sum(r for _, r in cands)
    return sel, passed / len(cands), 1 - C(len(cands) - passed) / den


def main(dev="cuda:0", n=4, window=12):
    t = pq.read_table(sys.argv[1]).to_pydict()
    keep = [i for i, task in enumerate(t["task_id"]) if task in HELDOUT]
    S = torch.tensor([t["state_embedding"][i] for i in keep], dtype=torch.float32)
    A = torch.tensor([t["action_embedding"][i] for i in keep], dtype=torch.float32)
    res = {}
    for name, path in (("clm_deepswe_finetuned", FT), ("clm_v0.1_base_zeroshot", BASE)):
        sh, ah = heads(path, dev)
        with torch.no_grad():
            sc = torch.cat([(F.normalize(sh(S[i:i + 8192].to(dev)), dim=-1) *
                             F.normalize(ah(A[i:i + 8192].to(dev)), dim=-1)).sum(-1).cpu()
                            for i in range(0, len(S), 8192)])
        traj = defaultdict(list); info = {}
        for j, i in enumerate(keep):
            tid = t["trajectory_id"][i]
            traj[tid].append((t["step_idx"][i], float(sc[j])))
            info[tid] = (t["task_id"][i], int(float(t["reward"][i] or 0) > 0.5))
        by_task = defaultdict(list)
        for tid, steps in traj.items():
            s = [v for _, v in sorted(steps)][-window:]
            by_task[info[tid][0]].append((sum(s) / len(s), info[tid][1]))
        tot = [best_of_n(c, min(n, len(c))) for c in by_task.values()]
        res[name] = {k: round(100 * sum(x[i] for x in tot) / len(tot), 2) for i, k in enumerate(("selected", "pass@1", "oracle"))}
        res[name]["tasks"] = len(by_task)
        print(name, res[name], flush=True)
    return res


if __name__ == "__main__":
    r = main()
    Path(sys.argv[2]).write_text(json.dumps(r, indent=1))
