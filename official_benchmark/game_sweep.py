#!/usr/bin/env python3
"""Play lockstep T-Rex (shield off, labeled prompt) for many head checkpoints in parallel.

Encoder vectors are shared through vcache/<encoder>.pt (see benchmark_honest.py --vector-cache):
each job starts from a copy, and the new texts are merged back at the end, so after a few runs
a checkpoint costs only CPU time (the planner) and a few ms of heads per decision.

Use validation seeds (default 100-104) to pick checkpoints; keep seeds 0-4 for the final test.

    python game_sweep.py --checkpoints ../stage1_qwen_6m/epoch0{05,10,15,20}.pt --name qwen6m --jobs 6
    python game_sweep.py --run-dir ../stage1_qwen_6m --top 3 --name qwen6m
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PY = sys.executable


def encoder_of(path):
    if path == "clm":
        return "qwen"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    w = ck["clm"]["state_head.input_layer.weight"] if "clm" in ck else ck["state_head"]["input_layer.weight"]
    return ck.get("encoder") or {3840: "gemma", 4096: "qwen"}[w.shape[1]]


def top_epochs(run_dir, k):
    """The k saved epochs with the best (safe_macro, agree_macro) on the replay probe, plus the last epoch."""
    rows = json.loads((run_dir / "history.json").read_text())["epochs"]
    saved = [r for r in rows if (run_dir / f"epoch{r['epoch']:03d}.pt").exists()]
    ranked = sorted(saved, key=lambda r: (r["replay"]["safe_macro"], r["replay"]["agree_macro"]), reverse=True)
    picks = [r["epoch"] for r in ranked[:k]] + [rows[-1]["epoch"]]
    out = [str(run_dir / f"epoch{e:03d}.pt") for e in dict.fromkeys(picks)]
    best = run_dir / "best_replay.pt"  # runs that keep only some epochs still have the replay-best one
    if best.exists() and torch.load(best, map_location="cpu", weights_only=False)["epoch"] not in picks:
        out.insert(0, str(best))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", default=[], help="head checkpoints, or 'clm'")
    ap.add_argument("--run-dir", nargs="+", default=[],
                    help="train_stage1.py output dirs: add their --top best saved epochs by replay score + the last")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--name", required=True, help="results/sweep_<name>.json")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--devices", nargs="+", default=["cuda:0"], help="for encoding cache misses (round robin)")
    a = ap.parse_args()
    for d in a.run_dir:
        a.checkpoints += top_epochs(Path(d), a.top)
    assert a.checkpoints, "nothing to play"

    vdir = HERE / "vcache"
    work = vdir / f"sweep_{a.name}_{os.getpid()}"  # unique: concurrent sweeps of one name must not share it
    work.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, ck in enumerate(a.checkpoints):
        enc = encoder_of(ck)
        tag = ck.replace("../", "").replace("/", "_").removesuffix(".pt")
        cache = work / f"{tag}.pt"
        if (vdir / f"{enc}.pt").exists():
            shutil.copy(vdir / f"{enc}.pt", cache)
        out = HERE / f"results/sweeps/{a.name}/{tag}_seed{a.seed}x{a.seeds}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        policy = ["--policy", "clm"] if ck == "clm" else ["--policy", "stage1", "--checkpoint", ck]
        dev = a.devices[i % len(a.devices)]
        cmd = [PY, str(HERE / "benchmark_honest.py"), *policy, "--no-guard", "--lockstep", "6",
               "--seed", str(a.seed), "--seeds", str(a.seeds), "--encoder-device", dev, "--head-device", dev,
               "--vector-cache", str(cache), "--out", str(out),
               "--trace", str(HERE / f"results/traces/sweeps/{a.name}/{tag}_seed{a.seed}")]
        jobs.append((ck, enc, cache, out, cmd))

    def run(job):
        ck, enc, cache, out, cmd = job
        log = out.with_suffix(".log")
        with open(log, "w") as f:
            code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
        # the process aborts at exit ("terminate called without an active exception") after writing the JSON
        if not out.exists():
            return ck, {"error": f"exit {code}, see {log}"}
        s = json.loads(out.read_text())["summary"]
        return ck, {k: s[k] for k in ("deaths", "survived", "mean_best_score", "mean_agreement_with_planner",
                                      "seeds")}

    with ThreadPoolExecutor(a.jobs) as pool:
        results = {}
        for ck, r in pool.map(run, jobs):
            results[ck] = r
            print(f"{ck:55s} {json.dumps(r)}", flush=True)

    for enc in {j[1] for j in jobs}:
        merged = torch.load(vdir / f"{enc}.pt", weights_only=False) if (vdir / f"{enc}.pt").exists() else {}
        before = len(merged)
        for _, e, cache, _, _ in jobs:
            if e == enc and cache.exists():
                merged.update(torch.load(cache, weights_only=False))
        torch.save(merged, vdir / f"{enc}.pt")
        print(f"vector cache {enc}: {before} -> {len(merged)} texts")
    shutil.rmtree(work)
    table = HERE / f"results/sweep_{a.name}.json"
    old = json.loads(table.read_text()) if table.exists() else {}
    old.update({f"{ck}@seed{a.seed}x{a.seeds}": r for ck, r in results.items()})
    table.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
