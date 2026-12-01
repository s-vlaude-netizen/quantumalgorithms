"""Experiment 064 -- exact (integer-arithmetic) certificate of the unit-weight lattice of a graph spec of exp059 (haar:, gp:, haar33, json:<path>[:<index>]).

usage: python experiments/exp064_certify_graph.py --graph json:results/exp063_n19_seed9_mg5.json:0
"""
from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp050_first_kind_search_numpy import Problem  # noqa: E402
from experiments.exp051_certify_first_kind import certify  # noqa: E402
from experiments.exp059_vertex_deleted import graph_edges  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--graph", required=True)
    a = ap.parse_args()
    t0 = time.time()
    N, E = graph_edges(a.graph)
    n = N - 1
    prob = Problem(n); fa = prob.f_an()
    index = {p: i for i, p in enumerate(prob.pairs)}
    rho = np.full(len(prob.pairs), 1e-12)
    for e in E:
        rho[index[e]] = 1.0
    fl = prob.value(np.log(rho)) - fa
    ex = float(certify(n, {e: Fraction(1) for e in E}))
    print(f"{a.graph}: n = {n}, {len(E)} edges, float {fl*1e3:+.6f}e-3, exact {ex*1e3:+.6f}e-3   [{time.time()-t0:.0f} s]")
