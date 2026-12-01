"""Experiment 061 -- is the unit-weight lattice of a graph a local minimum of log Iso in the space of ALL pair weights?

Two tests for any graph spec of exp059 (haar:<m>:<D>, gp:<m>:<k>, haar33):
  gradient : base weights 1 on the edges, eps0 on every other pair; d f / d rho_ij = (d f / d log rho_ij) / rho_ij.  A negative value on a non-edge means that adding it lowers f
             (first order); on the edges the derivative vanishes by symmetry for edge-transitive graphs.
  perturb  : start L-BFGS over all n(n+1)/2 weights from the lattice with every log-weight perturbed by N(0, sigma^2); report where it ends.

usage: python experiments/exp061_local_checks.py gradient --graph haar:7:0,1,3
       python experiments/exp061_local_checks.py perturb --graph gp:10:3 --sigma 0.2 --trials 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp050_first_kind_search_numpy import Problem, lbfgs  # noqa: E402
from experiments.exp059_vertex_deleted import graph_edges  # noqa: E402


def setup(spec, eps0):
    N, E = graph_edges(spec)
    n = N - 1
    prob = Problem(n); fa = prob.f_an()
    index = {p: i for i, p in enumerate(prob.pairs)}
    base = np.full(len(prob.pairs), eps0)
    for e in E:
        base[index[e]] = 1.0
    return n, prob, fa, E, index, base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gradient", "perturb"]); ap.add_argument("--graph", required=True)
    ap.add_argument("--sigma", type=float, default=0.3); ap.add_argument("--trials", type=int, default=3); ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    if a.mode == "gradient":
        for eps0 in (1e-3, 1e-4):
            n, prob, fa, E, index, rho = setup(a.graph, eps0)
            f, g = prob.value_grad(np.log(rho))
            dfd = g / rho
            ed = [index[e] for e in E]
            ne = [k for k, p in enumerate(prob.pairs) if p not in E]
            print(f"{a.graph} (n={n}, eps0={eps0:g}): f - f(A_n*) = {(f-fa)*1e3:+.5f}e-3, {len(ed)} edges, {len(ne)} non-edges")
            print(f"   d f/d rho on edges: min {dfd[ed].min():+.3e} max {dfd[ed].max():+.3e};  on non-edges: min {dfd[ne].min():+.3e} (negative = adding it helps) max {dfd[ne].max():+.3e}", flush=True)
    else:
        n, prob, fa, E, index, base = setup(a.graph, 1e-3)
        print(f"{a.graph} (n={n}): start (eps0 = 1e-3) f - f(A_n*) = {(prob.value(np.log(base))-fa)*1e3:+.5f}e-3")
        rng = np.random.default_rng(a.seed)
        for t in range(a.trials):
            x0 = np.log(base) + rng.normal(0, a.sigma, len(base))
            x, f, g, it = lbfgs(prob.value_grad, x0, maxit=300)
            w = np.exp(x); w = w / w.max()
            print(f"   trial {t}: sigma {a.sigma}: ends at {(f-fa)*1e3:+.5f}e-3 after {it} iterations, {int((w > 0.05).sum())} weights above 5% of the largest (edges: {len(E)})   [{time.time()-t0:.0f} s]", flush=True)
