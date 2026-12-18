"""Experiment 055 -- how often does a Wyckoff-orbit pass find a structure that is there?

Result 105's census stopped at three orbits and 16 cells per primitive cell because the Frank-Kasper
structures sigma, mu, chi, C36, P and delta need more.  The extension (Result 106) searches four and five
orbits and up to 30 cells.  A negative result from it is only worth as much as the chance that a pass
would have found a structure of that size, so this script measures that chance on the structures we know.

For each Frank-Kasper structure of Result 101 it reads the space group and the Wyckoff-orbit combination
off the builder of experiment 043 with spglib, then runs the census optimiser of experiment 053 on exactly
that combination from random starts, *without* the adaptive stop, and records every restart.

* per-restart hit rate: the fraction of restarts whose flat cost reaches the flat cost of the exact
  structure (equal-volume Laguerre cells at the builder's positions and box) to ``tol``;
* per-pass recovery rate: the same restarts cut into passes of four, with the census's stopping rule
  (stop when the two best costs agree within 1e-3, or after three restarts all abandoned above the
  prescreen cost), counting the passes whose best cost reaches the structure;
* the best cost found and whether the best structure has the face histogram of the known structure.

The orbit combination is given.  What is measured is the optimiser's reach, not the enumeration's.

Usage:
  OMP_NUM_THREADS=1 python experiments/exp055_orbit_calibration.py --workers 4
  OMP_NUM_THREADS=1 python experiments/exp055_orbit_calibration.py --structures sigma chi --restarts 32 --jobs 4
"""
from __future__ import annotations
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spglib
from qres.bench import RESULTS_DIR
from experiments import exp053_symmetric_foam_search as E

STRUCTURES = ["bcc", "A15", "Z", "C15", "C14", "mu", "chi", "C36", "sigma", "P", "delta"]
PRESCREEN = 5.6


def _get(ds, key):
    return ds[key] if isinstance(ds, dict) else getattr(ds, key)


def reference(name: str) -> dict:
    """Space group and Wyckoff-orbit combination of a Frank-Kasper structure of Result 101 (or bcc)."""
    from experiments.exp043_kelvin_search import build, point_set
    box, pts = point_set("bcc") if name == "bcc" else build(name)
    box, pts = np.asarray(box, float), np.asarray(pts, float)
    frac = (pts @ np.linalg.inv(box)) % 1.0
    ds = spglib.get_symmetry_dataset((box, frac, [1] * len(frac)), symprec=1e-3)   # C14's builder needs 1e-4 or looser; every group is the same from 1e-4 to 1e-2
    sg = int(_get(ds, "number"))
    letters_of_atom = [("A" if w == "\u03b1" else w) for w in _get(ds, "wyckoffs")]
    reps = sorted(set(int(r) for r in np.asarray(_get(ds, "equivalent_atoms"))))
    table = E.wyckoff_letters(sg)
    index = {t["letter"]: i for i, t in enumerate(table)}
    combo = tuple(sorted(index[letters_of_atom[r]] for r in reps))
    spec = None
    for s in range(50):
        spec = E.spec_from_letters(sg, combo, np.random.default_rng(s))
        if spec is not None:
            break
    flat = E.baseline([name])[name]["flat_cost"]
    return {"name": name, "sg": sg, "hall": E.HALL_PYXTAL[sg], "combo": list(combo),
            "letters": [f"{table[i]['mult']}{table[i]['letter']}" for i in combo],
            "orbits": len(combo), "cells": len(pts), "M": spec.M if spec else None,
            "nprim": spec.M / spec.centring if spec else None, "baseline_flat_cost": flat}


def adaptive_pass(costs, prescreen=PRESCREEN, limit=4):
    """Best cost of one census pass given the restarts' costs in order (None = no start found)."""
    got = []
    for c in costs[:limit]:
        if c is None:
            continue
        got.append(c)
        s = sorted(got)
        if len(s) >= 2 and s[1] - s[0] < 1e-3:
            break
        if len(s) >= 3 and s[0] > prescreen:
            break
    return min(got) if got else None


def job(args):
    ref, ji, restarts, seed, settings = args
    rep = {"tag": f"cal_{settings['tag']}_{ref['name']}", "seed": seed, "tries": 40, "clip": settings["clip"],
           "prescreen_evals": settings["prescreen_evals"], "polish_above": settings["polish_above"],
           "best_of": settings["best_of"], "redraw": settings["redraw"]}
    rec = E.census_job((ref["sg"], ji, tuple(ref["combo"]), restarts, settings["prescreen"], 700, False, rep))
    return ref["name"], rec


def analyse(ref: dict, records: list, tol: float, prescreen: float = PRESCREEN) -> dict:
    target = ref["baseline_flat_cost"] + tol
    costs = [c for r in records for c in r.get("restart_costs", []) if c is not None]
    hits = [c for c in costs if c <= target]
    passes = []
    for r in records:
        rc = r.get("restart_costs", [])
        passes += [adaptive_pass(rc[i:i + 4], prescreen) for i in range(0, len(rc) - len(rc) % 4, 4)]
    done = [p for p in passes if p is not None]
    bests = [r for r in records if "cost" in r]
    best = min(bests, key=lambda r: r["cost"]) if bests else None
    match = E.match_known(best) if best else None
    secs = [r["seconds"] for r in records if "seconds" in r]
    n_rest = sum(len(r.get("restart_costs", [])) for r in records)
    return {**ref, "target": target, "restarts": len(costs), "jobs": len(records),
            "restart_hits": len(hits), "restart_hit_rate": len(hits) / max(len(costs), 1),
            "abandoned_above_prescreen": sum(c > prescreen for c in costs),
            "passes": len(passes), "pass_hits": sum(p <= target for p in done),
            "pass_recovery_rate": sum(p <= target for p in done) / max(len(passes), 1),
            "best_cost": best["cost"] if best else None,
            "best_below_baseline_by": ref["baseline_flat_cost"] - best["cost"] if best else None,
            "best_histogram_matches": match,
            "lowest_costs": sorted(costs)[:8],
            "seconds_per_restart": sum(secs) / max(n_rest, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", nargs="*", default=STRUCTURES)
    ap.add_argument("--restarts", type=int, default=32, help="restarts per job (no adaptive stop)")
    ap.add_argument("--jobs", type=int, default=4, help="independent jobs (seeds) per structure")
    ap.add_argument("--seed", type=int, default=555)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="exp055_calibration.json")
    ap.add_argument("--clip", type=float, default=1.1, help="log of the largest lattice axis ratio (1.1: ratio 3, census v1)")
    ap.add_argument("--prescreen-evals", type=int, default=250)
    ap.add_argument("--prescreen", type=float, default=PRESCREEN)
    ap.add_argument("--polish-above", type=float, default=5.45)
    ap.add_argument("--best-of", type=int, default=1, help="each restart starts from the cheapest of this many random starts")
    ap.add_argument("--redraw", action="store_true")
    ap.add_argument("--tag", default=None, help="cache name of this setting (default: derived from the settings)")
    a = ap.parse_args()
    settings = {"clip": a.clip, "prescreen_evals": a.prescreen_evals, "prescreen": a.prescreen,
                "polish_above": a.polish_above, "best_of": a.best_of, "redraw": a.redraw,
                "tag": a.tag or f"c{a.clip:g}_p{a.prescreen_evals}x{a.prescreen:g}_q{a.polish_above:g}_b{a.best_of}{'r' if a.redraw else ''}"}
    refs = {n: reference(n) for n in a.structures}
    for n, r in refs.items():
        print(f"{n}: sg {r['sg']} {','.join(r['letters'])} ({r['orbits']} orbits, {r['cells']} cells, "
              f"baseline flat {r['baseline_flat_cost']:.5f})", flush=True)
    jobs = [(refs[n], ji, a.restarts, a.seed, settings) for n in a.structures for ji in range(a.jobs)]
    t0 = time.time()
    got: dict[str, list] = {n: [] for n in a.structures}
    with Pool(a.workers) as pool:
        for n, rec in pool.imap_unordered(job, jobs):
            got[n].append(rec)
    out = {"settings": settings, "restarts_per_job": a.restarts, "jobs_per_structure": a.jobs, "tol": a.tol, "seed": a.seed,
           "wall_seconds": round(time.time() - t0), "structures": {}}
    for n in a.structures:
        s = analyse(refs[n], got[n], a.tol, a.prescreen)
        out["structures"][n] = s
        print(f"{n:6s} per restart {s['restart_hits']:3d}/{s['restarts']:3d} = {s['restart_hit_rate']:.2f}   "
              f"per pass {s['pass_hits']:2d}/{s['passes']:2d} = {s['pass_recovery_rate']:.2f}   "
              f"best {s['best_cost']:.5f} (baseline {s['baseline_flat_cost']:.5f})   "
              f"{s['seconds_per_restart']:.1f} s/restart   {s['best_histogram_matches']}", flush=True)
    (RESULTS_DIR / a.out).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
