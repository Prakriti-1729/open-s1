#!/usr/bin/env python3
"""Record T-Rex games frame by frame for the side-by-side demo viewer (demo/trex/index.html).

Plays through official_benchmark/benchmark_honest.py's own play_model, with the same settings as the
test-seed sweeps (lockstep 6, shield off, labelled candidates, 60 s per seed), so a recording is the
benchmark run, not a re-implementation of it. Two hooks are added:
  - every game.step() appends a compact frame (dino, obstacles, score, deaths, the decision in force);
  - every applied decision keeps the exact text the model saw (facts + the three labelled options),
    its probabilities, its pick, and the planner's best and safe sets.

One system per process (each loads at most one encoder, and only for texts not in the vector cache):
    python -I demo/trex/record.py --system clm --out demo/trex/data/clm.json
    python -I demo/trex/record.py --system layer_gemma_L36_s0/best_replay.pt --out demo/trex/data/gemma_L36.json
"""

import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "official_benchmark"
sys.path.insert(0, str(BENCH))

import benchmark_honest as bh  # noqa: E402  (sets up the trex and clm import paths)
from game_sweep import encoder_of  # noqa: E402
from trex.engine import KINDS  # noqa: E402

KIND_INDEX = {name: i for i, name in enumerate(KINDS)}  # cactusSmall, cactusLarge, pterodactyl
_ask = threading.local()


class RecordingPilot(bh.Pilot):
    """The harness's Pilot, plus a frame log and a log of applied decisions with their prompt text."""

    current = None  # the most recently built instance; play_model builds exactly one per seed

    def __init__(self, brain, **kwargs):
        backend = brain.backend
        if not getattr(backend, "_recording", False):
            ask = backend.ask

            def recording_ask(state, questions):
                _ask.prompt = (state, questions["action"]["criteria"])
                return ask(state, questions)

            backend.ask, backend._recording = recording_ask, True
        if not getattr(brain, "_recording", False):
            think = brain.think

            def recording_think(*args):
                _ask.prompt = None
                result = think(*args)
                if _ask.prompt:
                    result["facts"], result["criteria"] = _ask.prompt
                return result

            brain.think, brain._recording = recording_think, True

        super().__init__(brain, **kwargs)
        self.frames, self.decisions = [], []
        RecordingPilot.current = self
        game, step = self.game, self.game.step

        def recording_step():
            step()
            t = game.trex
            obstacles = [[KIND_INDEX[o.kind.name], round(o.x, 1), o.y, o.width, o.size]
                         for o in game.obstacles if not o.remove and o.x < 600]
            self.frames.append([round(t.y, 1), int(t.ducking), int(game.crashed), game.score, game.deaths,
                                game.run_index, self.last.seq if self.last else 0, obstacles])

        game.step = recording_step
        record = self.stats.record

        def recording_record(d):
            self.decisions.append({
                "seq": d.seq, "frame": len(self.frames), "facts": getattr(d, "facts", None),
                "criteria": getattr(d, "criteria", None),
                "p": {a: round(v, 4) for a, v in d.probabilities.items()},
                "proposed": d.proposed, "executed": d.executed, "best": d.best, "safe": d.safe,
                "agreed": d.agreed, "airborne": d.airborne, "threat": d.threat,
            })
            return record(d)

        self.stats.record = recording_record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="'clm' or a heads checkpoint path relative to the repo root")
    ap.add_argument("--label", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--lockstep", type=int, default=6)
    ap.add_argument("--device", default="cuda:0", help="encoder and heads")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    bh.ENCODER_DEVICE = bh.HEAD_DEVICE = a.device
    bh.Pilot = RecordingPilot  # play_model looks Pilot up in its module globals
    checkpoint = None if a.system == "clm" else str(ROOT / a.system)
    encoder = encoder_of("clm" if a.system == "clm" else checkpoint)
    # Read the shared vector cache through a private copy (game_sweep.py does the same); merged back at the end.
    shared = BENCH / "vcache" / f"{encoder}.pt"
    private = Path(a.out).with_suffix(f".{encoder}.vcache.pt")
    if shared.exists():
        shutil.copy(shared, private)
    bh.load_vector_cache(str(private))

    games = []
    for seed in range(a.seed, a.seed + a.seeds):
        t0 = time.time()
        row = bh.play_model(None, "clm" if a.system == "clm" else "stage1", False, checkpoint, seed, a.duration,
                            shield=False, lockstep=a.lockstep, inflight=1, course_style="original",
                            prompt="labeled", candidates="labeled")
        bh.save_vector_cache(str(private))
        p = RecordingPilot.current
        print(f"seed {seed}: deaths={row['deaths']} best_score={row['best_score']} decisions={row['decisions']} "
              f"agreement={row['agreement_with_planner']} errors={row['errors']} frames={len(p.frames)} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        if row["errors"]:
            raise SystemExit(f"model errors in seed {seed}: {row['last_error']}")
        games.append({"seed": seed, "deaths": row["deaths"], "best_score": row["best_score"],
                      "decisions": row["decisions"], "agreement": row["agreement_with_planner"],
                      "frames": p.frames, "log": p.decisions})

    out = {
        "system": a.system, "label": a.label or a.system, "encoder": encoder,
        "settings": {"lockstep": a.lockstep, "shield": False, "candidates": "labeled", "prompt": "labeled",
                     "duration_s": a.duration},
        "frame_fields": ["dino_y", "ducking", "crashed", "score", "deaths", "run", "decision_seq", "obstacles"],
        "obstacle_fields": ["kind", "x", "y", "width", "size"], "kinds": list(KINDS),
        "recorded": time.strftime("%Y-%m-%d %H:%M"), "games": games,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {a.out}: deaths {sum(g['deaths'] for g in games)} over {len(games)} seeds")

    # Merge new vectors into the shared cache (other runs may have extended it meanwhile).
    import torch
    merged = torch.load(shared, weights_only=False) if shared.exists() else {}
    merged.update(torch.load(private, weights_only=False))
    torch.save(merged, shared)
    private.unlink()


if __name__ == "__main__":
    sys.setswitchinterval(0.001)
    main()
