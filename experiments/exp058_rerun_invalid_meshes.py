"""Experiment 058 -- redo the curved relaxations whose mesh was invalid.

A relaxation of a foam rebuilt from a screened record gave an extrapolated cost below the sphere's 4.836
(0.85 to 4.67 in Results 105, 106 and 111: structures of a few cells in the monoclinic and triclinic groups,
with vertices of two or three cells).  Those were excluded as "mesh construction failures".  The cause is in
`structure_foam`: the periodic power diagram looks at the images within one lattice step of the cell, which
misses neighbours in a skewed or needle-like basis (angles near 30 degrees, axis ratios of 10:1).
`structure_foam` now reduces the basis and raises the reach until the foam reproduces the record's flat cost
(Result 111).  This script finds every refined record with an extrapolated cost below the sphere's in the given
refined files, moves its cached relaxation aside, relaxes it again, and writes old and new values side by side.

Usage:
  OMP_NUM_THREADS=1 python experiments/exp058_rerun_invalid_meshes.py --workers 4
"""
from __future__ import annotations
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qres.bench import RESULTS_DIR
from experiments import exp053_symmetric_foam_search as E

SPHERE = (36 * np.pi) ** (1 / 3)        # the cost of a ball, 4.83598: no partition into equal volumes is below it
FILES = ["exp053_census_refined.json", "exp053_census_refined_v2.json", "exp053_census_refined_v3.json",
         "exp053_census_refined_v4.json", "exp053_census_refined_v5.json", "exp053_census_refined_v6_o4.json",
         "exp053_census_refined_v6_t4.json", "exp053_census_refined_v7.json", "exp053_census_refined_v8.json"]


def find_record(sg, seed, cost):
    """The census record with this group, seed and screen cost, from any cache directory."""
    for d in sorted((RESULTS_DIR / "raw").glob("exp053*")):
        if d.name == "exp053r" or "cal" in d.name or d.name == "exp053":
            continue
        for f in d.glob(f"sg{sg:03d}_c*.json"):
            r = json.loads(f.read_text())
            if r.get("seed") == seed and abs(r.get("cost", 0.0) - cost) < 1e-9 and "positions" in r:
                r["census"], r["hall"] = True, E.HALL_PYXTAL[r["sg"]]
                return r, d.name
    return None, None


def job(item):
    rec = item["record"]
    cached = E.RAW2 / f"sg{rec['sg']:03d}_c{rec['seed']}.json"
    if cached.exists():
        old = json.loads(cached.read_text())
        if abs(old.get("screen_cost", -1) - rec["cost"]) < 1e-9:
            cached.rename(cached.with_name(cached.stem + "_invalid_mesh.json"))
    t0 = time.time()
    new = E.refine_job(rec)
    new["seconds"] = round(time.time() - t0, 1)
    return {"file": item["file"], "source": item["source"], "sg": rec["sg"], "seed": rec["seed"],
            "screen_cost": rec["cost"], "old_extrapolated": item["old"], "new": new}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="exp058_rerun_invalid_meshes.json")
    ap.add_argument("--list-only", action="store_true")
    a = ap.parse_args()
    items = []
    for fn in FILES:
        for r in json.loads((RESULTS_DIR / fn).read_text())["relaxed"]:
            ext = r.get("extrapolated")
            if ext is not None and ext >= SPHERE:
                continue
            rec, src = find_record(r["sg"], r["seed"], r["screen_cost"])
            print(fn, r["sg"], r["seed"], "screen", round(r["screen_cost"], 5), "old extrapolated", ext,
                  "record from", src, flush=True)
            if rec is not None:
                items.append({"file": fn, "source": src, "record": rec, "old": ext})
    if a.list_only:
        return
    with Pool(a.workers) as pool:
        out = pool.map(job, items, chunksize=1)
    for o in out:
        n = o["new"]
        print(o["file"], o["sg"], o["seed"], "old", o["old_extrapolated"], "new", n.get("extrapolated"), n.get("error", ""))
    (RESULTS_DIR / a.out).write_text(json.dumps({"sphere": float(SPHERE), "results": out}, default=float))


if __name__ == "__main__":
    main()
