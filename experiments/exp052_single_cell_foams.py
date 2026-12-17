"""Experiment 052 -- foams with one cell per lattice point: is anything below Kelvin's 5.3063?

Hales & Song (arXiv:2609.00997) prove the truncated octahedron optimal among *flat* parallelohedra.
Whether Kelvin's *curved* foam is optimal among foams that have a single cell per lattice point is
open.  This is the numerical companion: take lattices of Voronoi's first kind (every 3-D lattice is
one) with random Selling parameters rho_ij (i < j in 0..3), build the one-cell periodic Voronoi
foam, relax it with curved faces and the lattice free (exp042 relaxer, mesh levels 1 and 2,
Richardson-extrapolated) and record where it ends.

Usage: python experiments/exp052_single_cell_foams.py [--per-sigma 100] [--sigmas 0.4 1.0 1.8]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.exp050_random_foam_search import cached, relax_start
from qres.bench import RESULTS_DIR

KELVIN, WEAIRE_PHELAN = 5.30626, 5.28834
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]
OUT = RESULTS_DIR / "exp052_single_cell_foams.json"


def box_from_selling(rho):
    """Rows = lattice basis b1, b2, b3 of an obtuse superbase with b_i . b_j = -rho_ij (b0 = -sum)."""
    r = dict(zip(PAIRS, rho))
    G = np.zeros((3, 3))
    for i in range(1, 4):
        G[i - 1, i - 1] = sum(r[min(i, j), max(i, j)] for j in range(4) if j != i)
        for j in range(1, 4):
            if j != i:
                G[i - 1, j - 1] = -r[min(i, j), max(i, j)]
    return np.linalg.cholesky(G)


def one_lattice(rho):
    box = box_from_selling(rho)
    rec = relax_start({"points": [[0.0, 0.0, 0.0]], "box": box.tolist()}, levels=(1, 2))
    return {"rho": list(rho), "level_costs": [o["cost"] for o in rec["relaxed"]],
            "volume_error": rec["relaxed"][-1]["volume_error"], "extrapolated": rec["extrapolated"]}


def job(args):
    tag, rho = args
    return tag, cached(f"exp052_{tag}", one_lattice, tuple(float(x) for x in rho))


def samples(sigmas, per_sigma):
    out = [("bcc", np.ones(6)), ("fcc_like", np.array([1, 1, 1, 1, 0.02, 0.02]))]
    for s in sigmas:
        rng = np.random.default_rng(int(1000 * s) + 7)
        for k in range(per_sigma):
            out.append((f"s{s}_r{k}", np.exp(s * rng.normal(size=6))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sigma", type=int, default=100)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.4, 1.0, 1.8])
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    jobs = samples(a.sigmas, a.per_sigma)
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = dict(pool.imap_unordered(job, jobs))
    else:
        res = dict(map(job, jobs))
    rows = []
    for tag, rho in jobs:
        r = res[tag]
        rows.append({"tag": tag, **{k: r.get(k) for k in ("rho", "extrapolated", "level_costs", "volume_error", "error")}})
    good = [r for r in rows if r.get("extrapolated") is not None]
    costs = np.array([r["extrapolated"] for r in good])
    summary = {"kelvin": KELVIN, "weaire_phelan": WEAIRE_PHELAN, "runs": len(rows), "failed": len(rows) - len(good),
               "min_cost": float(costs.min()), "max_cost": float(costs.max()),
               "below_kelvin_by_more_than_2e-5": int((costs < KELVIN - 2e-5).sum()),
               "within_2e-4_of_kelvin": int((abs(costs - KELVIN) < 2e-4).sum()),
               "above_kelvin_by_more_than_2e-4": int((costs > KELVIN + 2e-4).sum())}
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
