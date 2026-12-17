"""Experiment 051 -- are the relaxed Frank-Kasper foams of Result 101 minima or saddles?

Result 101 relaxes each crystal foam from its symmetric Voronoi start.  A gradient
method started on a symmetric configuration stays on the symmetric subspace, so a
foam that is a saddle of the full problem (unstable to a symmetry-breaking or to a
cell-doubling mode) would still be reported at its symmetric value.  Here every foam
is started again from its seeds shaken by Gaussian noise, in the primitive cell and
in the doubled cell (period doubling along the first box vector), relaxed with the
box free at mesh level 1, and compared with the unperturbed level-1 cost.
A lower cost means the symmetric foam was a saddle.  (No topology changes happen in the
relaxer: a descent that would need an edge to shrink to zero shows up as a failed or
stalled run, not as a different topology.)

Usage: python experiments/exp051_foam_stability.py [--structures A15 Kelvin ...] [--workers 1]
"""
from __future__ import annotations
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.exp042_kelvin_problem import periodic_voronoi, relax, triangulate
from experiments.exp043_kelvin_search import build, point_set
from experiments.exp050_random_foam_search import census
from qres.bench import RESULTS_DIR

RAW = RESULTS_DIR / "raw" / "exp051"
OUT = RESULTS_DIR / "exp051_foam_stability.json"


def start(name, supercell, noise, seed):
    if name == "Kelvin":
        box, pts = point_set("bcc")
    else:
        box, pts = build(name)
    if supercell == 2:
        pts = np.vstack([pts, pts + box[0]])
        box = box.copy()
        box[0] = 2 * box[0]
    n = len(pts)
    scale = (abs(np.linalg.det(box)) / n) ** (1 / 3)
    if noise > 0:
        pts = pts + np.random.default_rng(seed).normal(0, noise * scale, pts.shape)
    return periodic_voronoi(pts, box)


def one(job):
    name, supercell, noise, seed, level = job
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{name}_s{supercell}_n{noise}_r{seed}_L{level}.json"
    if f.exists():
        return json.loads(f.read_text())
    t = time.time()
    try:
        foam = start(name, supercell, noise, seed)
        faces = census(foam)["faces_per_cell"]
        mesh = triangulate(foam, level)
        res = relax(mesh, free_box=True)
        mean_v = abs(np.linalg.det(res["box"])) / mesh["cells"]
        out = {"cost": 2 * res["area"] / mesh["cells"] / mean_v ** (2 / 3),
               "volume_error": res["volume_error"], "faces_per_cell": faces}
    except Exception as e:
        out = {"error": repr(e)}
    out.update(name=name, supercell=supercell, noise=noise, seed=seed, level=level,
               cells=len(foam["points"]) if "foam" in dir() else None,
               seconds=round(time.time() - t))
    f.write_text(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", nargs="+",
                    default=["A15", "Kelvin", "C15", "Z", "delta", "C14", "mu"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--max-doubled-cells", type=int, default=16)
    ap.add_argument("--out", default=OUT.name, help="summary file name inside results/")
    a = ap.parse_args()
    jobs = []
    for name in a.structures:
        jobs.append((name, 1, 0.0, 0, a.level))
        for s in range(a.seeds):
            jobs.append((name, 1, a.noise, s, a.level))
            jobs.append((name, 2, a.noise, s, a.level))
    with Pool(a.workers) as pool:
        results = list(pool.imap_unordered(one, jobs))
    table = {}
    for r in results:
        table.setdefault(r["name"], []).append(r)
    summary = {}
    for name, rs in table.items():
        base = [r for r in rs if r["noise"] == 0 and "error" not in r]
        base_cost = base[0]["cost"] if base else None
        rows = sorted([r for r in rs if r["noise"] > 0], key=lambda r: (r["supercell"], r["seed"]))
        base_faces = census(start(name, 1, 0.0, 0))["faces_per_cell"] if base else None
        summary[name] = {"unperturbed": base_cost, "cells": base[0]["cells"] if base else None,
                         "perturbed": [{k: r.get(k) for k in ("supercell", "seed", "cost", "volume_error",
                                                              "error", "seconds", "faces_per_cell")} for r in rows]}
        for row, r in zip(summary[name]["perturbed"], rows):
            row["lower_by"] = (base_cost - row["cost"]) if base_cost and row.get("cost") else None
            if base_faces is not None and row.get("faces_per_cell") is not None:
                row["topology_kept"] = row["faces_per_cell"] == {k: v * r["supercell"] for k, v in base_faces.items()}
    (RESULTS_DIR / a.out).write_text(json.dumps({"noise": a.noise, "level": a.level, "structures": summary}, indent=1))
    for name, v in summary.items():
        print(name, v["unperturbed"], [(r["supercell"], None if r["lower_by"] is None else f"{r['lower_by']:+.2e}")
                                       for r in v["perturbed"]])


if __name__ == "__main__":
    main()
