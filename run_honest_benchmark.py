#!/usr/bin/env python3
"""Run the full honest T-Rex table: every policy × shield on/off through official_benchmark/benchmark_honest.py.

    python run_honest_benchmark.py                          # all policies, shield off and on
    python run_honest_benchmark.py --policies stage1 clm --shield off --encoder-device cuda:0 --head-device cuda:0

Shield-on results are recorded but are not a model comparison (always_run survives 5/5 with the shield on).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "official_benchmark" / "benchmark_honest.py"
RESULTS = ROOT / "official_benchmark" / "results"
ALL = ["random", "always_run", "always_jump", "stage1", "stage2", "stage3", "clm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--shield", choices=("off", "on", "both"), default="both")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--candidates", choices=("labeled", "fixed"), default="labeled")
    ap.add_argument("--encoder-device", default="cuda:1")
    ap.add_argument("--head-device", default="cuda:0")
    ap.add_argument("--tag", default="table")
    args = ap.parse_args()

    shields = {"off": [False], "on": [True], "both": [False, True]}[args.shield]
    rows = []
    for shield in shields:
        for policy in args.policies:
            name = f"{args.tag}_{policy}_{'on' if shield else 'off'}"
            out = RESULTS / f"{name}.json"
            cmd = [sys.executable, str(BENCH), "--policy", policy, "--seeds", str(args.seeds),
                   "--duration", str(args.duration), "--candidates", args.candidates,
                   "--encoder-device", args.encoder_device, "--head-device", args.head_device, "--out", str(out)]
            if not shield:
                cmd.append("--no-guard")
            print(f"Running {policy} shield={'on' if shield else 'off'} ...", flush=True)
            with open(RESULTS / f"{name}.log", "w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=BENCH.parent)
            # benchmark_honest aborts during thread teardown after writing results, so check the file instead
            if not out.exists():
                print(f"  FAILED, see {name}.log", flush=True)
                continue
            s = json.loads(out.read_text())["summary"]
            rows.append({"policy": policy, "shield": shield, **{k: s.get(k) for k in (
                "survived", "seeds", "deaths", "mean_best_score", "mean_decisions",
                "mean_agreement_with_planner", "model_ms_p50_median", "emergency_saves", "answers_discarded")}})
            print(f"  deaths={s['deaths']} score={s['mean_best_score']} agreement={s['mean_agreement_with_planner']}", flush=True)

    (RESULTS / f"{args.tag}_baselines.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{'policy':<12}{'shield':<8}{'surv':<7}{'deaths':<8}{'score':<9}{'agree':<8}{'model_ms':<9}")
    for r in rows:
        print(f"{r['policy']:<12}{'on' if r['shield'] else 'off':<8}{r['survived']}/{r['seeds']:<5}{r['deaths']:<8}"
              f"{r['mean_best_score']:<9}{r['mean_agreement_with_planner']:<8}{r['model_ms_p50_median']:<9}")


if __name__ == "__main__":
    main()
