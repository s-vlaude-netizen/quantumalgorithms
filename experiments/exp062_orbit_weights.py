"""Experiment 062 -- optimise the weights of the edge classes of a symmetric graph (one weight per class), then certify.

Haar graph H(Z_m, D): one class per d in D.  Generalized Petersen graph GP(m, k): outer cycle, spokes, inner cycle.  L-BFGS over the log class weights with the analytic
gradient of exp050 summed over the classes; non-edges are held at 1e-12.  Rational rounding and an exact certificate (exp051) at the end.

usage: python experiments/exp062_orbit_weights.py --graph gp:11:3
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
from experiments.exp050_first_kind_search_numpy import Problem, lbfgs  # noqa: E402
from experiments.exp051_certify_first_kind import certify  # noqa: E402

ZERO = 1e-12


def classes(spec):
    kind, *rest = spec.split(":")
    if kind == "gp":
        m, k = int(rest[0]), int(rest[1])
        norm = lambda a, b: (min(a, b), max(a, b))
        outer = {norm(i, (i + 1) % m) for i in range(m)}
        spoke = {norm(i, m + i) for i in range(m)}
        inner = {norm(m + i, m + (i + k) % m) for i in range(m)}
        return 2 * m, [sorted(outer), sorted(spoke), sorted(inner)], ["outer", "spokes", "inner"]
    if kind == "haar":
        m = int(rest[0]); D = [int(d) for d in rest[1].split(",")]
        return 2 * m, [[(a, m + (a + d) % m) for a in range(m)] for d in D], [f"d={d}" for d in D]
    raise ValueError(spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--graph", required=True)
    a = ap.parse_args()
    t0 = time.time()
    N, cls, names = classes(a.graph)
    n = N - 1
    prob = Problem(n); fa = prob.f_an()
    index = {p: i for i, p in enumerate(prob.pairs)}
    cls_idx = [[index[e] for e in c] for c in cls]

    def rho_of(xc):
        rho = np.full(len(prob.pairs), ZERO)
        for k, idx in enumerate(cls_idx):
            rho[idx] = np.exp(xc[k])
        return rho

    def fun(xc):
        rho = rho_of(xc)
        f, g = prob.value_grad(np.log(rho))
        return f, np.array([g[idx].sum() for idx in cls_idx])

    x0 = np.zeros(len(cls))
    f0 = fun(x0)[0] - fa
    x, f, g, it = lbfgs(fun, x0, maxit=100)
    w = np.exp(x - x[0])
    print(f"{a.graph} (n={n}): unit weights {f0*1e3:+.5f}e-3; optimised class weights {dict(zip(names, np.round(w, 5)))}: {(f-fa)*1e3:+.5f}e-3 after {it} iterations   [{time.time()-t0:.0f} s]", flush=True)
    wr = [Fraction(float(v)).limit_denominator(10**5) for v in w]
    rho = {e: wr[k] for k, c in enumerate(cls) for e in c}
    ex = float(certify(n, rho))
    print(f"   exact certificate for the rounded weights {[str(v) for v in wr]}: {ex*1e3:+.6f}e-3   [{time.time()-t0:.0f} s]")
    tag = a.graph.replace(":", "_").replace(",", "-")
    (Path(__file__).resolve().parents[1] / "results" / f"exp062_{tag}.json").write_text(json.dumps(
        {"graph": a.graph, "n": n, "unit": f0, "class_weights": [float(v) for v in w], "optimised": f - fa, "exact_rounded": ex, "rounded": [str(v) for v in wr]}, indent=1))
