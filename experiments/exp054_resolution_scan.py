"""exp054: how a degenerate symmetric foam resolves, scanned over many shakes.

A symmetric Laguerre foam can have vertices where six cells meet (an octahedral arrangement).
Plateau's laws forbid them: such a vertex opens into four four-valent vertices, and there are three
ways to do it (the three diagonals of the octahedron). exp053's refine() shakes the sites at random
and keeps the best of a few shakes. This script samples many shakes of one census record, relaxes
each at mesh level 1 only, groups the results by combinatorial type (face counts and polygon sizes
per cell) and writes the lowest cost per type. The best types can then be relaxed at finer levels
with --finer.

    python3 experiments/exp054_resolution_scan.py --record 159:10 --first 0 --last 200 --workers 4
    python3 experiments/exp054_resolution_scan.py --record 159:10 --finer 5 --levels 1 2 3

A record of another census pass is named with its tag: ``--record t4/94:110`` reads raw/exp053t4/sg094_c110.json.
A record kept in results/ is named by its path: ``--record results/exp056_p42mbc_24cell_record.json``.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import exp053_symmetric_foam_search as m          # noqa: E402
from exp042_kelvin_problem import flat_cost       # noqa: E402

RAW = ROOT / "results" / "raw" / "exp054"
RECORD = None


def signature(foam):
    """Combinatorial type: for every cell the sorted polygon sizes of its faces, as a sorted multiset."""
    per_cell = [[] for _ in foam["points"]]
    for face in foam["faces"]:
        a, b = face["cells"]
        size = len(face["polygon"])
        per_cell[a].append(size)
        per_cell[b].append(size)
    return tuple(sorted(tuple(sorted(c)) for c in per_cell))


def parse_spec(spec):
    """``sg:index`` (the first census pass) or ``tag/sg:index`` (raw/exp053<tag>)."""
    if spec.endswith(".json"):
        rec = json.loads((ROOT / spec).read_text())
        return "file", rec["sg"], rec["seed"]
    tag, _, rest = spec.rpartition("/")
    sg, ci = map(int, rest.split(":"))
    return tag or None, sg, ci


def load_record(spec):
    tag, sg, ci = parse_spec(spec)
    if tag == "file":
        return json.loads((ROOT / spec).read_text())
    if tag:
        f = ROOT / "results" / "raw" / f"exp053{tag}" / f"sg{sg:03d}_c{ci}.json"
        if not f.exists():
            raise SystemExit(f"census record {spec} not found")
        return json.loads(f.read_text())
    for r in m.load_trials(m.RAWE):
        if r["sg"] == sg and r["seed"] == ci:
            return r
    raise SystemExit(f"census record {spec} not found")


def shake_job(job):
    spec, seed, noise, levels = job
    tag, sg, ci = parse_spec(spec)
    path = RAW / f"{tag + '_' if tag else ''}sg{sg:03d}_c{ci}_s{seed}_n{noise:g}_L{''.join(map(str, levels))}.json"
    if path.exists():
        return json.loads(path.read_text())
    rec = load_record(spec)
    foam = m.structure_foam(rec, noise=noise, seed=seed)
    flat, meas = flat_cost(foam)
    out = {"seed": seed, "noise": noise, "flat": float(flat), "cells": len(foam["points"]),
           "vertex_cells": {str(k): v for k, v in meas["vertex_cells"].items()},
           "signature": [list(c) for c in signature(foam)]}
    try:
        rel, ext = m._relax_levels(foam, levels)
        out.update({"relaxed": rel, "extrapolated": ext})
    except Exception as exc:                       # a relaxation that fails is recorded, not hidden
        out["error"] = repr(exc)
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def group(results):
    types = {}
    for r in results:
        if "relaxed" not in r or set(r["vertex_cells"]) != {"4"}:
            continue
        types.setdefault(json.dumps(r["signature"]), []).append(r)
    rows = []
    for key, rs in types.items():
        best = min(rs, key=lambda r: r["relaxed"][-1]["cost"])
        rows.append({"count": len(rs), "best_seed": best["seed"], "best_cost": best["relaxed"][-1]["cost"],
                     "worst_cost": max(r["relaxed"][-1]["cost"] for r in rs),
                     "volume_error": best["relaxed"][-1]["volume_error"],
                     "faces_per_cell": sorted(len(c) for c in json.loads(key)),
                     "vertices": sum(best["vertex_cells"].values())})
    return sorted(rows, key=lambda r: r["best_cost"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help="census record as sg:index")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--noise", type=float, default=2e-3)
    ap.add_argument("--levels", type=int, nargs="+", default=[1])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--finer", type=int, default=0, help="relax the best N types of an earlier scan at --levels")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = Path(a.record).stem if a.record.endswith(".json") else a.record.replace(":", "_").replace("/", "_")
    if a.finer:
        prev = json.loads((ROOT / "results" / f"exp054_scan_{tag}.json").read_text())
        seeds = [t["best_seed"] for t in prev["types"][:a.finer]]
        jobs = [(a.record, s, a.noise, tuple(a.levels)) for s in seeds]
        out = ROOT / "results" / (a.out or f"exp054_finer_{tag}.json")
    else:
        jobs = [(a.record, s, a.noise, tuple(a.levels)) for s in range(a.first, a.last)]
        out = ROOT / "results" / (a.out or f"exp054_scan_{tag}.json")
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = list(pool.imap_unordered(shake_job, jobs))
    else:
        res = [shake_job(j) for j in jobs]
    if a.finer:
        res.sort(key=lambda r: r["extrapolated"] if "extrapolated" in r else 9)
        out.write_text(json.dumps({"record": a.record, "levels": a.levels, "variants": res}, indent=1))
        for r in res:
            print(r["seed"], [round(o["cost"], 6) for o in r.get("relaxed", [])], round(r.get("extrapolated", 0), 6))
        return
    rows = group(res)
    n4 = sum(1 for r in res if set(r["vertex_cells"]) == {"4"})
    summary = {"record": a.record, "noise": a.noise, "levels": a.levels, "shakes": len(res),
               "all_four_valent": n4, "failed": sum(1 for r in res if "error" in r), "types": rows}
    out.write_text(json.dumps(summary, indent=1))
    print(len(res), "shakes,", n4, "four-valent,", len(rows), "types")
    for r in rows[:15]:
        print(f"cost {r['best_cost']:.6f} (worst {r['worst_cost']:.6f}) x{r['count']:3d} seed {r['best_seed']:3d} "
              f"faces {r['faces_per_cell']} vertices {r['vertices']}")


if __name__ == "__main__":
    main()
