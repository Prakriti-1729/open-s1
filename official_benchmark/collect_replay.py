#!/usr/bin/env python3
"""Collect a replay probe: the exact (state, criteria) texts the model is asked during T-Rex play.

The planner plays (it picks the "Best." option), with probability --eps a random action instead and
with probability --lazy "run" (reacting late), so the dino also reaches states a weaker model would
put it in (needless jumps, must-jump-now moments, late ducks, deaths).
Every question is recorded with the planner's labels and the situation it belongs to:

  air_unsafe     dino is airborne and some option is Unsafe ("Drops onto the X" / "Lands on the X")
  air_safe       dino is airborne, every option is Safe (mid-air jump and run do the same thing)
  ground_unsafe  on the ground, at least one option is "Unsafe. ... Collision."
  ground_best    on the ground, an obstacle is near, all options Safe, one "Best." (timing matters)
  calm           nothing to react to ("Keeps running" / "Jumps for no reason")

Same harness as benchmark_honest.py (lockstep, shield off, labeled prompt). Seeds default to
100+ so they do not coincide with the benchmark seeds 0-4. Output: results/replay_probe.json

    python collect_replay.py --seeds 20 --duration 60 --eps 0.2
    (parallel: run several with --first-seed/--out, then --merge part*.json)
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "clm_reference/examples/t_rex"))
sys.path.insert(0, str(HERE / "clm_reference/src"))
from trex.brain import LocalBrain, think  # noqa: E402
from trex.engine import FPS  # noqa: E402
from trex.pilot import Arena, Pilot  # noqa: E402
from trex.planner import ACTIONS, Planner  # noqa: E402
from clm.schema import build_pairs  # noqa: E402


def situation(state, criteria):
    texts = list(criteria.values())
    unsafe = any(t.startswith("Unsafe.") for t in texts)
    if "The dino is in the air." in state:
        return "air_unsafe" if unsafe else "air_safe"
    if unsafe:
        return "ground_unsafe"
    if "Nothing ahead." in state or any("Keeps running" in t for t in texts):
        return "calm"
    return "ground_best"


class OracleBackend:
    name = model = detail = "replay-oracle"
    usd_per_token = 0.0

    def __init__(self, eps, rng, lazy=0.0):
        self.eps, self.rng, self.lazy, self.last = eps, rng, lazy, None

    def ask(self, state, questions):
        criteria = questions["action"]["criteria"]
        best = next(a for a, t in criteria.items() if t.endswith("Best."))
        r = self.rng.random()
        pick = self.rng.choice(ACTIONS) if r < self.eps else "run" if r < self.eps + self.lazy else best
        self.last = (state, questions, best)
        return {"action": {"probabilities": {a: float(a == pick) for a in ACTIONS}}}, 1.0, 0

    def close(self):
        pass


class OracleBrain(LocalBrain):
    def __init__(self, eps, seed, lazy=0.0):
        self.backend = OracleBackend(eps, random.Random(seed), lazy)
        self.planner = Planner()
        self.inflight = 1
        self.describe(self.backend)
        self.records = []

    def think(self, snap, timing, prompt, guarded):
        result = think(self.planner, self.backend, snap, timing, prompt, guarded)
        state, questions, best = self.backend.last
        criteria = questions["action"]["criteria"]
        state_text, keys, texts = build_pairs(state, questions)["action"]
        self.records.append({
            "state": state, "state_text": state_text, "keys": keys, "texts": texts,
            "best": best, "safe": result["safe"], "airborne": result["airborne"], "threat": result["threat"],
            "situation": situation(state, criteria),
        })
        return result


def collect(seed, duration, eps, lockstep, lazy=0.0):
    brain = OracleBrain(eps, seed, lazy)
    pilot = Pilot(brain, guarded=False, prompt="labeled", lockstep=lockstep, seed=seed)
    arena = Arena([pilot], lockstep=lockstep)
    try:
        arena.start()
        while arena.game_frames[0] < int(duration * FPS):
            arena.advance()
            pilot.game.drain_events()
    finally:
        pilot.close()
    return brain.records, pilot.game.deaths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--lazy", type=float, default=0.0,
                    help="probability of holding run instead of the Best action (reaches must-act-now states)")
    ap.add_argument("--lockstep", type=int, default=6)
    ap.add_argument("--out", default=str(HERE / "results/replay_probe.json"))
    ap.add_argument("--merge", nargs="+", default=None, help="merge part files (from parallel runs) into --out")
    a = ap.parse_args()

    unique, total = {}, 0
    if a.merge:
        parts = [json.loads(Path(f).read_text()) for f in a.merge]
        for part in parts:
            total += part["questions_seen"]
            for r in part["items"]:
                unique.setdefault((r["state_text"], tuple(r["texts"])), r)
        a.seeds = sum(p["config"]["seeds"] for p in parts)
        a.first_seed = min(p["config"]["first_seed"] for p in parts)
    for seed in ([] if a.merge else range(a.first_seed, a.first_seed + a.seeds)):
        records, deaths = collect(seed, a.duration, a.eps, a.lockstep, a.lazy)
        total += len(records)
        for r in records:
            unique.setdefault((r["state_text"], tuple(r["texts"])), r)
        print(f"seed {seed}: {len(records)} questions, {deaths} deaths, {len(unique)} unique so far", flush=True)
    items = list(unique.values())
    counts = Counter(r["situation"] for r in items)
    Path(a.out).write_text(json.dumps({"config": vars(a), "questions_seen": total, "situations": counts,
                                       "items": items}, indent=0))
    print(f"saved {a.out}: {len(items)} unique questions from {total}; {dict(counts)}")


if __name__ == "__main__":
    main()
