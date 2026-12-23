"""Experiment 058 -- redo the curved relaxations whose mesh was invalid.

A relaxation of a foam rebuilt from a screened record gave an extrapolated cost below the sphere's 4.836
(0.85 to 4.67 in Results 105, 106 and 111: structures of a few cells in the monoclinic and triclinic groups,
with vertices of two or three cells).  Those were excluded as "mesh construction failures".  The cause is in
`structure_foam`: the periodic power diagram looks at the images within one lattice step of the cell, which
misses neighbours in a skewed or needle-like basis (angles near 30 degrees, axis ratios of 10:1).
`structure_foam` now reduces the basis and raises the reach until the foam reproduces the record's flat cost
(Result 111).  This script finds every refined record with an extrapolated cost below the sphere's in the given
refined files, moves its cached relaxation aside, relaxes it again, and writes old and new values side by side.

A second kind of invalid mesh came out of the image reach itself: for a thin lattice (Imma, 1.1 x 3.4 x 3.7) one
lattice step of images gives a diagram whose flat cost is right to 1e-5 but which has vertices of three cells, and
the minimum over the shaken variants then picks such a variant.  ``--cache`` therefore also looks through the cached
relaxations (results/raw/exp053r) for a chosen variant with vertices of one to three cells, whatever its cost.

Usage:
  OMP_NUM_THREADS=1 python experiments/exp058_rerun_invalid_meshes.py --workers 4
  OMP_NUM_THREADS=1 python experiments/exp058_rerun_invalid_meshes.py --cache --workers 4 --out exp058b_rerun_thin_lattices.json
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
    """The record with this group, seed and screen cost: a census record from any cache directory, or a random-start
    trial of the first searches (results/raw/exp053, files ``sg###_s<seed>.json``, ``sg###_k3n16_s<seed>.json``...)."""
    for trial in sorted((RESULTS_DIR / "raw" / "exp053").glob(f"sg{sg:03d}_*s{seed}.json")):
        r = json.loads(trial.read_text())
        if r.get("seed") == seed and abs(r.get("cost", 0.0) - cost) < 1e-9 and "positions" in r:
            return r, "exp053/" + trial.name
    for d in sorted((RESULTS_DIR / "raw").glob("exp053*")):
        if d.name == "exp053r" or "cal" in d.name or d.name == "exp053":
            continue
        for f in d.glob(f"sg{sg:03d}_c*.json"):
            r = json.loads(f.read_text())
            if r.get("seed") == seed and abs(r.get("cost", 0.0) - cost) < 1e-9 and "positions" in r:
                r["census"], r["hall"] = True, E.HALL_PYXTAL[r["sg"]]
                return r, d.name
    return None, None


def chosen_vertices(rec):
    """The vertex valences of the foam the stored relaxation used: the variant with the lowest extrapolated cost."""
    variants = rec.get("variants")
    return min(variants, key=lambda v: v["extrapolated"])["vertex_cells"] if variants else rec.get("vertex_cells", {})


def cache_items():
    """Cached relaxations whose chosen foam had vertices of one to three cells, or whose cost is below the sphere's."""
    items = []
    for f in sorted(E.RAW2.glob("sg*.json")):
        if any(t in f.name for t in ("invalid_mesh", "error_singular", "_screen")):
            continue
        r = json.loads(f.read_text())
        if "error" in r or "extrapolated" not in r:
            continue
        bad = any(k in chosen_vertices(r) for k in ("1", "2", "3"))
        if not bad and r["extrapolated"] >= SPHERE:
            continue
        rec, src = find_record(r["sg"], r["seed"], r["screen_cost"])
        print(f.name, "screen", round(r["screen_cost"], 5), "extrapolated", round(r["extrapolated"], 5),
              "vertices", chosen_vertices(r), "record from", src, flush=True)
        if rec is not None:
            items.append({"file": f.name, "source": src, "record": rec, "old": r["extrapolated"]})
    return items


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
    ap.add_argument("--cache", action="store_true", help="look through the cached relaxations instead of the files")
    a = ap.parse_args()
    items = cache_items() if a.cache else []
    for fn in [] if a.cache else FILES:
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
