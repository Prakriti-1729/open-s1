#!/usr/bin/env python3
"""Zero-shot benchmark suite: CLM-v0.1-8B vs our Gemma 4 12B System One, no training on any benchmark.

    python -I run_suite.py --system clm --device cuda:0
    python -I run_suite.py --system ../layer_gemma_L36_s0/best_replay.pt --device cuda:1

Benchmarks (inputs, candidates and truncation identical for both systems):
  banking77  PolyAI/banking77 test (3,080). State = message, candidates = the 77 intent names ("card_arrival" ->
             "card arrival"), as in CLM's examples/banking77 (its reference head: 13.4% zero-shot). Top-1 accuracy.
  bfcl       Berkeley Function-Calling Leaderboard v3 `multiple` (200) and `live_multiple` (1,053): pick the right
             function for the user request. State = user turn(s), candidates = "name: description" of each offered
             function. Function-selection accuracy (not BFCL's full AST/argument check).
  qa         Held-out Nemotron-CC HQA pairs: the validation-split (blake2b(doc_id) % 100 == 0) pairs among the first
             200,704 of the stream, never trained on by our heads. State = "Document:...Question:...", the pool of
             all their answers as candidates. Recall@1/@5, MRR; plus within-document choice (only the other answers
             to the same document as distractors). CLM's pretraining data is drawn from the same source and may
             include these pairs.
  swe        SWE-bench Verified, Gemini-3-flash OpenHands trajectories (100 tasks x 3, graded): best-of-3 verifier
             with CLM's DeepSWE rule (step score = cosine(state, action), trajectory = mean of the final 12 steps,
             exact expectation over ties), plus AUROC of the trajectory score for `resolved`.
"""
import argparse
import ast
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "zeroshot_data"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def choice_accuracy(sys1, states, cand_lists, golds, smax=2048, amax=128):
    """Top-1 accuracy; candidates per item may differ. golds: index into each item's candidate list."""
    zs = sys1.states(states, smax)
    flat = list(dict.fromkeys(c for cl in cand_lists for c in cl))
    za = dict(zip(flat, sys1.actions(flat, amax)))
    hits = 0
    for s, cl, g in zip(zs, cand_lists, golds):
        sc = torch.stack([za[c] for c in cl]) @ s
        hits += int(sc.argmax()) == g
    return hits / len(states)


def bfcl_half(item_id):
    """BFCL has no dev split: items are split in two halves by a hash of their id (scorecard.py)."""
    return "dev" if hashlib.blake2b(item_id.encode(), digest_size=4).digest()[0] % 2 == 0 else "test"


def banking77(sys1, split="test"):
    """split: test (3,080, CLM's published number) or dev (the 10,003-row train split; we never train on it)."""
    import pyarrow.parquet as pq
    t = pq.read_table(DATA / f"banking77/data/{'train' if split == 'dev' else 'test'}-00000-of-00001.parquet")
    names = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    names = [n.replace("_", " ") for n in names]
    d = t.to_pydict()
    acc = choice_accuracy(sys1, d["text"], [names] * len(d["text"]), d["label"])
    return {"test_accuracy": round(100 * acc, 2), "n": len(d["text"]), "chance": round(100 / 77, 2)}


def bfcl(sys1, split="all"):
    """split: all, or the dev / test half of the items (bfcl_half)."""
    out = {}
    for sub in ("multiple", "live_multiple"):
        qs = [json.loads(l) for l in open(DATA / f"bfcl/BFCL_v3_{sub}.json")]
        ans = {a["id"]: a for a in map(json.loads, open(DATA / f"bfcl/possible_answer/BFCL_v3_{sub}.json"))}
        states, cands, golds = [], [], []
        for q in qs:
            if q["id"] not in ans or (split != "all" and bfcl_half(q["id"]) != split):
                continue
            names = [f["name"] for f in q["function"]]
            gold = list(ans[q["id"]]["ground_truth"][0])[0]
            if gold not in names or len(set(names)) < 2:
                continue
            turns = [m["content"] for turn in q["question"] for m in turn if m["role"] in ("user", "system")]
            states.append("\n".join(turns))
            cands.append([f"{f['name']}: {f.get('description', '')}" for f in q["function"]])
            golds.append(names.index(gold))
        acc = choice_accuracy(sys1, states, cands, golds, amax=256)
        out[sub] = {"accuracy": round(100 * acc, 2), "n": len(states),
                      "chance": round(100 * sum(1 / len(c) for c in cands) / len(cands), 2)}
    return out


def qa(sys1, split="dev"):
    """split dev: validation-split pairs among stream positions 0-200,703 (also the training runs' val set);
    test: validation-split pairs among positions 200,704-401,407 (zeroshot_data/qa_test_pool.json), never used."""
    if split == "test":
        pairs = [tuple(p) for p in json.loads((DATA / "qa_test_pool.json").read_text())["pairs"]]
    elif (DATA / "qa_dev_pool.json").exists():
        pairs = [tuple(p) for p in json.loads((DATA / "qa_dev_pool.json").read_text())["pairs"]]
    else:
        from encode_layers import stream_pairs
        from train_stage1 import is_validation
        pairs = [p for p in stream_pairs(200_704) if is_validation(p[0])]
        (DATA / "qa_dev_pool.json").write_text(json.dumps(
            {"source": "stream positions 0-200703, is_validation docs", "pairs": pairs}))
    zs = sys1.states([p[1] for p in pairs], 2048)
    za = sys1.actions([p[2] for p in pairs], 128)
    sim = zs @ za.T
    rank = (sim > sim.diag()[:, None]).sum(1)  # 0 = correct answer ranked first
    by_doc = defaultdict(list)
    for i, p in enumerate(pairs):
        by_doc[p[0]].append(i)
    hits = tot = 0
    for idx in by_doc.values():
        if len(idx) < 2:
            continue
        sub = sim[idx][:, idx]
        hits += int((sub.argmax(1) == torch.arange(len(idx))).sum())
        tot += len(idx)
    return {"pool_recall@1": round(100 * float((rank == 0).float().mean()), 2),
            "pool_recall@5": round(100 * float((rank < 5).float().mean()), 2),
            "pool_mrr": round(float((1 / (rank.float() + 1)).mean()), 4), "pool_size": len(pairs),
            "same_doc_accuracy": round(100 * hits / tot, 2), "same_doc_n": tot,
            "same_doc_chance": round(100 * sum(1 / len(v) for v in by_doc.values() if len(v) > 1) /
                                     sum(1 for v in by_doc.values() if len(v) > 1), 2)}


def _text(m):
    parts = [str(m.get("content") or "")]
    tc = m.get("tool_calls")
    if tc:
        try:
            calls = ast.literal_eval(tc) if isinstance(tc, str) else tc
            parts += [f"{c['function']['name']}({c['function'].get('arguments', '')})" for c in calls]
        except Exception:
            parts.append(str(tc)[:2000])
    return "\n".join(p for p in parts if p)


def swe_steps(row, window=12, task_chars=3000, hist_chars=6000):
    """(state, action) for the final `window` assistant turns. State = task + the most recent history."""
    msgs = row["messages"]
    task = next(_text(m) for m in msgs if m["role"] == "user")[:task_chars]
    idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"][-window:]
    steps = []
    for i in idx:
        hist = "\n\n".join(f"[{m['role']}]\n{_text(m)}" for m in msgs[:i] if m["role"] in ("assistant", "tool"))
        steps.append((f"Task:\n{task}\n\nHistory:\n{hist[-hist_chars:]}", _text(msgs[i])))
    return steps


def best_of_n(cands, n):  # CLM evaluation/bon_eval.py
    blocks = defaultdict(list)
    for s, r in cands:
        blocks[s].append(r)
    C = lambda k: math.comb(k, n) if k >= n else 0
    den, sel, lower = C(len(cands)), 0.0, 0
    for _, rs in sorted(blocks.items()):
        sel += (C(lower + len(rs)) - C(lower)) / den * sum(rs) / len(rs)
        lower += len(rs)
    return sel, sum(r for _, r in cands) / len(cands), 1 - C(len(cands) - sum(r for _, r in cands)) / den


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def swe(sys1):
    rows = [json.loads(l) for l in open(DATA / "swe_gemini3/data.jsonl")]
    steps = [swe_steps(r) for r in rows]
    zs = sys1.states([s for st in steps for s, _ in st], 2048)
    za = sys1.actions([a for st in steps for _, a in st], 512)
    cos = (zs * za).sum(-1).tolist()
    traj, k = [], 0
    for st in steps:
        traj.append(sum(cos[k:k + len(st)]) / len(st))
        k += len(st)
    by_task = defaultdict(list)
    for r, s in zip(rows, traj):
        by_task[r["instance_id"]].append((s, int(bool(r["resolved"]))))
    res = [best_of_n(c, min(3, len(c))) for c in by_task.values()]
    return {"bo3_selected": round(100 * sum(x[0] for x in res) / len(res), 2),
            "pass@1": round(100 * sum(x[1] for x in res) / len(res), 2),
            "oracle": round(100 * sum(x[2] for x in res) / len(res), 2), "tasks": len(by_task),
            "auroc_resolved": round(auroc(traj, [int(bool(r["resolved"])) for r in rows]), 4),
            "trajectories": len(rows)}


BENCHES = {"banking77": banking77, "bfcl": bfcl, "qa": qa, "swe": swe}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="clm, or a train_stage1.py checkpoint")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bench", nargs="+", default=list(BENCHES))
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    from scorer import System
    sys1 = System(a.system, a.device)
    tag = a.tag or ("clm" if a.system == "clm" else Path(a.system).parent.name + "_" + Path(a.system).stem)
    out = HERE / "results" / f"{tag}.json"
    out.parent.mkdir(exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    res["system"] = {"system": a.system, "encoder": sys1.encoder}
    for b in a.bench:
        t0 = time.time()
        res[b] = BENCHES[b](sys1)
        res[b]["seconds"] = round(time.time() - t0)
        sys1.save()
        print(b, json.dumps(res[b]), flush=True)
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
