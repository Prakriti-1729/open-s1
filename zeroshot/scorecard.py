#!/usr/bin/env python3
"""Scorecard: one number for "how close is this checkpoint to CLM as a general System One".

Four families, each scored as the fraction of CLM-v0.1-8B's lift over chance it reaches on the same items:

    family     dev split (select checkpoints here)            test split (report the picks only)
    trex       lockstep T-Rex deaths, seeds 100-104           seeds 0-4
    banking77  train split (10,003), top-1                    test split (3,080), top-1
    bfcl       dev half of multiple + live_multiple           test half (bfcl_half in run_suite.py)
    qa         Nemotron held-out pool, stream 0-200,703       fresh pool, stream 200,704-401,407

    score = (x - chance) / (CLM - chance)        T-Rex: (chance_deaths - deaths) / (chance_deaths - CLM_deaths)
    composite = mean over the 4 families of score clipped to [0, 1]

So 1.0 means "as good as CLM everywhere"; beating CLM on one family can't make up for chance on another.
T-Rex chance is the random policy on the same seeds (official_benchmark/results/sweeps/baselines/). SWE-bench is
reported on the test card but left out of the composite: no system, CLM included, beats random best-of-3 there.

    python -I scorecard.py dev --swept --device cuda:0        # every checkpoint with a validation-seed T-Rex run
    python -I scorecard.py dev --checkpoints ../stage2g_hn_s0/epoch006.pt
    python -I scorecard.py test --checkpoints ../a.pt ../b.pt --device cuda:0

Paths are relative to zeroshot/ (like run_suite.py). Per-system rows are cached in results/scorecard/<split>/;
the ranking goes to SCORECARD_<split>.md and results/scorecard/<split>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SWEEPS = ROOT / "official_benchmark/results/sweeps"
sys.path.insert(0, str(HERE))

# T-Rex is played in 5-seed blocks named by their first seed. Every checkpoint swept has dev block 100;
# the dev shortlist also has 105, 110, 115. Each block is scored against CLM and the random policy on the
# same seeds, and a checkpoint's T-Rex score is the mean over the blocks it has.
TREX_BLOCKS = {"dev": (100, 105, 110, 115), "test": (0,)}
FAMILIES = ("trex", "banking77", "bfcl", "qa")


def rel(ck):
    """Checkpoint path relative to the repo root ("clm" stays "clm")."""
    return ck if ck == "clm" else str((HERE / ck).resolve().relative_to(ROOT))


def tag_of(ck):  # game_sweep.py's tag for the same checkpoint
    return "clm" if ck == "clm" else rel(ck).replace("/", "_").removesuffix(".pt")


def trex(ck, split):
    """Lockstep deaths per 5-seed block {first seed: mean over recorded runs}, or None if no block was played."""
    blocks = {}
    for b in TREX_BLOCKS[split]:
        runs = []
        for f in SWEEPS.glob(f"*/{tag_of(ck)}_seed{b}x5.json"):
            s = json.loads(f.read_text())["summary"]
            if s.get("mode") == "lockstep6" and not s.get("shield") and s.get("seeds") == 5:
                runs.append(s["deaths"])
        if runs:
            blocks[b] = sum(runs) / len(runs)
    if not blocks:
        return None
    return {"blocks": blocks, "seeds": 5 * len(blocks), "deaths_per_5": sum(blocks.values()) / len(blocks)}


def trex_chance(split):
    """Random-policy deaths per block (only blocks that have a baseline run)."""
    out = {}
    for b in TREX_BLOCKS[split]:
        f = SWEEPS / f"baselines/random_seed{b}x5.json"
        if f.exists():
            out[b] = json.loads(f.read_text())["summary"]["deaths"]
    return out


def swept_checkpoints():
    """Every checkpoint that has a validation-seed T-Rex run and still exists on disk."""
    out = set()
    for f in SWEEPS.glob(f"*/*_seed{TREX_BLOCKS['dev'][0]}x5.json"):
        s = json.loads(f.read_text())["summary"]
        ck = s.get("checkpoint")
        if ck and (ROOT / "official_benchmark" / ck).exists():
            out.add(str(Path("..") / (ROOT / "official_benchmark" / ck).resolve().relative_to(ROOT)))
    return sorted(out)


def zero_shot(sys1, split):
    import run_suite as rs
    rows = {"banking77": rs.banking77(sys1, split)["test_accuracy"]}
    b = rs.bfcl(sys1, split)
    rows["bfcl"] = (b["multiple"]["accuracy"] + b["live_multiple"]["accuracy"]) / 2
    rows["bfcl_detail"] = b
    q = rs.qa(sys1, split)
    rows["qa"] = q["pool_recall@1"]
    rows["qa_detail"] = q
    if split == "test":
        rows["swe"] = rs.swe(sys1)
    return rows


def chance(split):
    """Chance level of each family on this split (independent of the system)."""
    import run_suite as rs
    out = {"trex": trex_chance(split), "banking77": round(100 / 77, 2)}
    c = []
    for sp in ("multiple", "live_multiple"):
        qs = [json.loads(l) for l in open(rs.DATA / f"bfcl/BFCL_v3_{sp}.json")]
        ans = {a["id"] for a in map(json.loads, open(rs.DATA / f"bfcl/possible_answer/BFCL_v3_{sp}.json"))}
        ks = [len(q["function"]) for q in qs if q["id"] in ans and rs.bfcl_half(q["id"]) == split
              and len({f["name"] for f in q["function"]}) >= 2]
        c.append(100 * sum(1 / k for k in ks) / len(ks))
    out["bfcl"] = sum(c) / 2
    pool = json.loads((rs.DATA / f"qa_{split}_pool.json").read_text())["pairs"]
    out["qa"] = 100 / len(pool)
    return out


def normalise(rows, clm, ch):
    sc = {}
    for f in FAMILIES:
        if rows.get(f) is None:
            sc[f] = None
        elif f == "trex":
            bl = [b for b in rows["trex"]["blocks"] if b in ch["trex"] and b in clm["trex"]["blocks"]]
            sc[f] = sum((ch["trex"][b] - rows["trex"]["blocks"][b]) / (ch["trex"][b] - clm["trex"]["blocks"][b])
                        for b in bl) / len(bl) if bl else None
        else:
            sc[f] = (rows[f] - ch[f]) / (clm[f] - ch[f])
    full = all(v is not None for v in sc.values())
    comp = sum(min(max(v, 0), 1) for v in sc.values()) / len(FAMILIES) if full else None
    return sc, comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("dev", "test"))
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--swept", action="store_true", help="add every checkpoint with a dev-seed T-Rex run")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--redo", action="store_true", help="recompute cached zero-shot rows")
    a = ap.parse_args()
    cks = list(dict.fromkeys(["clm"] + a.checkpoints + (swept_checkpoints() if a.swept else [])))

    from scorer import System  # puts official_benchmark/ on sys.path
    from game_sweep import encoder_of
    out_dir = HERE / "results/scorecard" / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, groups = {}, {}
    for ck in cks:
        groups.setdefault(encoder_of(ck), []).append(ck)
    for enc, members in groups.items():
        sys1 = None
        for ck in members:
            f = out_dir / f"{tag_of(ck)}.json"
            if f.exists() and not a.redo:
                r = json.loads(f.read_text())
            else:
                t0 = time.time()
                if sys1 is None:
                    sys1 = System(ck, a.device)
                else:
                    sys1.load_heads(ck)
                r = {"system": rel(ck), "encoder": enc, **zero_shot(sys1, a.split)}
                sys1.save()
                f.write_text(json.dumps(r, indent=1))
                print(f"{rel(ck):55s} {enc:10s} banking {r['banking77']:5.1f}  bfcl {r['bfcl']:5.1f}  "
                      f"qa {r['qa']:5.1f}  ({time.time() - t0:.0f} s)", flush=True)
            r["trex"] = trex(ck, a.split)  # always re-read: sweeps may have been run since
            rows[ck] = r
        if sys1 is not None:
            sys1.save()
            del sys1

    ch = chance(a.split)
    clm = rows["clm"]
    assert clm["trex"], f"no CLM T-Rex run on {a.split} seeds"
    table = []
    for ck, r in rows.items():
        sc, comp = normalise(r, clm, ch)
        table.append({"system": rel(ck), "encoder": r["encoder"], "composite": comp, "scores": sc,
                      "raw": {"trex_deaths": r["trex"] and r["trex"]["deaths_per_5"],
                              "trex_seeds": r["trex"] and r["trex"]["seeds"], "banking77": r["banking77"],
                              "bfcl": r["bfcl"], "qa": r["qa"]},
                      **({"swe": r["swe"]} if "swe" in r else {})})
    table.sort(key=lambda t: (t["composite"] is not None, t["composite"] or 0), reverse=True)
    (HERE / "results/scorecard" / f"{a.split}.json").write_text(
        json.dumps({"chance": ch, "clm": table and next(t for t in table if t["system"] == "clm"),
                    "rows": table}, indent=1))
    write_md(a.split, table, ch)


def write_md(split, table, ch):
    fmt = lambda v: "—" if v is None else f"{v:.2f}"
    lines = [f"# Scorecard ({split} split), generated by `zeroshot/scorecard.py {split}`", "",
             "Score per family = fraction of CLM's lift over chance on the same items (1.00 = CLM, 0 = chance); "
             "composite = mean of the four scores clipped to [0, 1].",
             "Chance: T-Rex " + ", ".join(f"{d} deaths on seeds {b}-{b + 4}" for b, d in ch["trex"].items())
             + f" (random policy), Banking77 {ch['banking77']:.1f}%, "
             f"BFCL {ch['bfcl']:.1f}%, Q&A {ch['qa']:.2f}%.", "",
             "| # | system | encoder | composite | T-Rex | Banking77 | BFCL | Q&A | T-Rex deaths per 5 games (seeds) "
             "| Banking77 % "
             "| BFCL % | Q&A R@1 % |" + (" SWE Bo3 % | SWE AUROC |" if split == "test" else ""),
             "|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if split == "test" else "")]
    for i, t in enumerate(table, 1):
        s, r = t["scores"], t["raw"]
        d = "—" if r["trex_deaths"] is None else f"{r['trex_deaths']:.1f} ({r['trex_seeds']})"
        row = (f"| {i} | `{t['system']}` | {t['encoder']} | **{fmt(t['composite'])}** | "
               + " | ".join(fmt(s[f]) for f in FAMILIES)
               + f" | {d} | {r['banking77']:.1f} | {r['bfcl']:.1f} | {r['qa']:.1f} |")
        if split == "test":
            row += f" {t['swe']['bo3_selected']:.1f} | {t['swe']['auroc_resolved']:.3f} |"
        lines.append(row)
    (HERE / f"SCORECARD_{split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + 2 + 25]))


if __name__ == "__main__":
    main()
