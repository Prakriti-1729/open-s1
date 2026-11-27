#!/usr/bin/env python3
"""Classify why each T-Rex death happened, from benchmark_honest.py --trace output.

For every crash, look at the last answer the game actually applied in that run before the
crash and put the death in one bucket:

  picked_unsafe        model's top choice was labelled Unsafe by the planner (bad decision)
  picked_safe_not_best model chose a Safe-but-not-Best action (e.g. ran when it should jump soon)
  followed_planner     model agreed with the planner, still died (timing / latency / planner margin)
  stale                no answer landed in the last WINDOW frames (answers late or discarded)

Also reports, over all decisions: how often the top choice was unsafe, agreement while a threat
is on screen, and how real answer latency compares with the latency the planner assumed.

usage: analyze_crashes.py TRACE_DIR [TRACE_DIR ...]
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

WINDOW = 45  # frames (0.75 s at 60 FPS)


def classify(crash, decisions):
    frame, run = crash["frame"], crash["run"]
    landed = [d for d in decisions if d["run"] == run and d["view_frame"] + d["latency_frames"] <= frame]
    recent = [d for d in landed if frame - (d["view_frame"] + d["latency_frames"]) <= WINDOW]
    late = sum(1 for e in crash.get("events", []) if "discarded" in e.get("event", ""))
    if not recent:
        return "stale", None, late
    d = recent[-1]
    if d["safe"] and d["safe"].get(d["proposed"]) is False:
        return "picked_unsafe", d, late
    if not d["agreed"]:
        return "picked_safe_not_best", d, late
    return "followed_planner", d, late


def analyze(trace_dir):
    files = sorted(Path(trace_dir).glob("seed*.json"))
    buckets, lates, examples = Counter(), [], []
    all_dec, threat_dec = [], []
    for f in files:
        t = json.loads(f.read_text())
        decs = t["decisions"]
        all_dec += decs
        threat_dec += [d for d in decs if d["threat"]]
        for c in t["crashes"]:
            kind, d, late = classify(c, decs)
            buckets[kind] += 1
            lates.append(late)
            if len(examples) < 6:
                snap = c.get("snapshot", {})
                examples.append({
                    "seed": t["seed"], "kind": kind, "score": c.get("score"),
                    "last": None if d is None else {k: d[k] for k in ("proposed", "best", "safe", "threat",
                                                                     "latency_frames", "expected_first")},
                    "probabilities": None if d is None else {k: round(v, 3) for k, v in d["probabilities"].items()},
                    "obstacles_at_crash": snap.get("obstacles"),
                    "late_discards_last_2s": late,
                })
    n = sum(buckets.values())
    unsafe = [d for d in all_dec if d["safe"] and d["safe"].get(d["proposed"]) is False]
    lat_gap = [d["latency_frames"] - (d["expected_first"][0] if isinstance(d["expected_first"], list) else 0)
               for d in all_dec if d["expected_first"]]
    proposals = Counter(d["proposed"] for d in threat_dec)
    best = Counter(d["best"] for d in threat_dec)
    return {
        "trace_dir": str(trace_dir),
        "seeds": len(files),
        "deaths": n,
        "death_causes": {k: f"{v} ({v / n:.0%})" for k, v in buckets.most_common()} if n else {},
        "decisions": len(all_dec),
        "top_choice_unsafe_rate": round(len(unsafe) / max(len(all_dec), 1), 3),
        "agreement_overall": round(sum(d["agreed"] for d in all_dec) / max(len(all_dec), 1), 3),
        "agreement_when_threat": round(sum(d["agreed"] for d in threat_dec) / max(len(threat_dec), 1), 3),
        "threat_decisions": len(threat_dec),
        "proposed_when_threat": dict(proposals),
        "planner_best_when_threat": dict(best),
        "latency_frames_p50": statistics.median(d["latency_frames"] for d in all_dec) if all_dec else None,
        "latency_minus_planner_assumed_p50": statistics.median(lat_gap) if lat_gap else None,
        "mean_late_discards_per_death": round(statistics.fmean(lates), 2) if lates else None,
        "examples": examples,
    }


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(analyze(d), indent=1, default=str))
