"""Experiment 058 -- generalized Petersen graphs GP(m, k) with unit weights as first-kind lattices.

GP(m, k) has the 2m vertices u_i, v_i (i in Z_m) and the edges u_i ~ u_{i+1}, u_i ~ v_i, v_i ~ v_{i+k} (1 <= k < m/2): a cubic graph with n + 1 = 2m
points.  GP(5,2) is the Petersen graph, GP(8,3) the Moebius-Kantor graph (also a Haar graph, exp057), GP(10,2) the dodecahedron, GP(10,3) the Desargues graph,
GP(12,5) the Nauru graph.  Every k is evaluated with weight 1 on the edges (1e-12 elsewhere); the best are certified exactly.

usage: python experiments/exp058_gp_scan.py --m 10 [--certify]      (n = 2m - 1)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp050_first_kind_search_numpy import Problem  # noqa: E402
from experiments.exp051_certify_first_kind import certify  # noqa: E402

ZERO = 1e-12


def gp_edges(m, k):
    E = set()
    for i in range(m):
        for a, b in ((i, (i + 1) % m), (i, m + i), (m + i, m + (i + k) % m)):
            E.add((min(a, b), max(a, b)))
    return E


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--m", type=int, required=True); ap.add_argument("--certify", action="store_true")
    a = ap.parse_args()
    n = 2 * a.m - 1
    prob = Problem(n); fa = prob.f_an()
    index = {p: i for i, p in enumerate(prob.pairs)}
    t0 = time.time()
    rows = []
    for k in range(1, (a.m + 1) // 2):
        if 2 * k == a.m:
            continue
        E = gp_edges(a.m, k)
        rho = np.full(len(prob.pairs), ZERO)
        for e in E:
            rho[index[e]] = 1.0
        rows.append({"k": k, "dlog": prob.value(np.log(rho)) - fa})
    rows.sort(key=lambda r: r["dlog"])
    print(f"n={n}: generalized Petersen graphs GP({a.m},k), unit weights, {len(rows)} graphs, {time.time()-t0:.0f} s")
    for r in rows:
        print(f"   k={r['k']}  dlog = {r['dlog']*1e3:+.4f}e-3")
    if a.certify:
        for r in rows[:2]:
            ex = certify(n, {e: Fraction(1) for e in gp_edges(a.m, r["k"])})
            r["exact_dlog"] = float(ex)
            print(f"   exact GP({a.m},{r['k']}): {float(ex)*1e3:+.6f}e-3")
    (Path(__file__).resolve().parents[1] / "results" / f"exp058_m{a.m}.json").write_text(json.dumps({"n": n, "m": a.m, "results": rows}, indent=1))
