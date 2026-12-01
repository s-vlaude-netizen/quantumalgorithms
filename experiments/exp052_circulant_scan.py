"""Experiment 052 -- first-kind lattices whose Selling parameters are circulant on Z_{n+1}.

The unconstrained global search of exp050 ends, for n = 10, 11 (and apparently 12), at lattices whose parameters live on a
4-regular circulant graph with two weight classes (n = 10: weight 1 on differences +-1 and ~0.81 on +-4 of Z_11; n = 11: 1 and
~0.94 on two difference classes of Z_12).  Here rho_ij = c_d with d = the circular distance of i and j in Z_{n+1}, so the
lattice has one parameter per distance class (floor((n+1)/2) of them) and the cyclic symmetry is imposed.  The search is cheap
(a handful of parameters) and finds the best circulant for each n; it is then certified in exact arithmetic with exp051.

usage:  python experiments/exp052_circulant_scan.py --n 10 --starts 40 [--sigma 2.0] [--seed 1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp050_first_kind_search_numpy import Problem, lbfgs  # noqa: E402
from experiments.exp051_certify_first_kind import certify  # noqa: E402
from fractions import Fraction  # noqa: E402


def class_structure(prob: Problem, group=None):
    """Class of the pair {i, j} = the difference i - j up to sign in the abelian group Z_g1 x Z_g2 x ... (default Z_{n+1})."""
    N1 = prob.N1
    group = tuple(group) if group else (N1,)
    assert int(np.prod(group)) == N1, "group order must equal n + 1"
    def coords(v):
        out = []
        for g in group:
            out.append(v % g); v //= g
        return tuple(out)
    def diff(i, j):
        a, b = coords(i), coords(j)
        d = tuple((x - y) % g for x, y, g in zip(a, b, group))
        nd = tuple((-x) % g for x, g in zip(d, group))
        return min(d, nd)
    labels = {}
    cls = []
    for (i, j) in prob.pairs:
        k = diff(i, j)
        if k not in labels:
            labels[k] = len(labels)
        cls.append(labels[k])
    return np.array(cls), len(labels)


def dihedral_tables(order):
    """Multiplication and inverse tables of the dihedral group of order `order` (even): element v = (k, e) = r^k s^e with k = v % m, e = v // m."""
    assert order % 2 == 0
    m = order // 2
    mul = np.zeros((order, order), dtype=int); inv = np.zeros(order, dtype=int)
    for v1 in range(order):
        k1, e1 = v1 % m, v1 // m
        inv[v1] = ((-k1) % m) if e1 == 0 else v1
        for v2 in range(order):
            k2, e2 = v2 % m, v2 // m
            mul[v1, v2] = ((k1 + (k2 if e1 == 0 else -k2)) % m) + m * ((e1 + e2) % 2)
    return mul, inv


def class_structure_cayley(prob: Problem, mul, inv):
    """Class of the pair {i, j} under left multiplication of a group acting regularly on the n + 1 points: {g_i^-1 g_j, g_j^-1 g_i}."""
    labels, cls = {}, []
    for (i, j) in prob.pairs:
        d1, d2 = int(mul[inv[i], j]), int(mul[inv[j], i])
        k = (min(d1, d2), max(d1, d2))
        if k not in labels:
            labels[k] = len(labels)
        cls.append(labels[k])
    return np.array(cls), len(labels)


def run(n, starts, sigma, seed, group=None):
    prob = Problem(n); fa = prob.f_an()
    if group == "dihedral":
        cls, ncl = class_structure_cayley(prob, *dihedral_tables(prob.N1))
    else:
        cls, ncl = class_structure(prob, group)
    rng = np.random.default_rng(seed)

    def fun(xc):
        f, g = prob.value_grad(xc[cls])
        return f, np.bincount(cls, weights=g, minlength=ncl)

    out = []
    for s in range(starts):
        x0 = rng.normal(0, sigma, ncl)
        x, f, g, it = lbfgs(fun, x0, maxit=300)
        c = np.exp(x - x.max())
        out.append({"dlog": f - fa, "c": [float(v) for v in c], "iterations": it, "gnorm": float(np.max(np.abs(g)))})
    out.sort(key=lambda r: r["dlog"])
    return out


def exact_value(n, cls, prob, weights, floor=1e-6, denom=10**6):
    """Round the class weights to rationals (weights below `floor` of the largest become 0) and certify exactly."""
    w = [Fraction(v).limit_denominator(denom) if v > floor else Fraction(0) for v in weights]
    rho = {prob.pairs[k]: w[cls[k]] for k in range(len(prob.pairs)) if w[cls[k]] != 0}
    return float(certify(n, rho)), [str(x) for x in w]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--starts", type=int, default=30)
    ap.add_argument("--sigma", type=float, default=2.0); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--group", type=str, default="", help="orders of the cyclic factors, e.g. 6,2 for Z_6 x Z_2")
    ap.add_argument("--certify", action="store_true", help="certify the best distinct results in exact arithmetic")
    a = ap.parse_args()
    group = ("dihedral" if a.group == "dihedral" else tuple(int(t) for t in a.group.split(","))) if a.group else None
    res = run(a.n, a.starts, a.sigma, a.seed, group)
    best = res[0]
    gname = f"D_{(a.n + 1) // 2} (dihedral, order {a.n + 1})" if group == "dihedral" else "x".join(f"Z_{g}" for g in (group or (a.n + 1,)))
    print(f"n={a.n} ({gname}): best Cayley-class log ratio vs A_n* = {best['dlog']*1e3:+.4f}e-3")
    print("   distance-class weights d=1..:", [round(v, 4) for v in best["c"]])
    distinct = sorted({round(r['dlog'] * 1e3, 3) for r in res})[:5]
    print("   lowest distinct end values (e-3):", distinct)
    if a.certify:
        prob = Problem(a.n)
        cls, ncl = class_structure_cayley(prob, *dihedral_tables(prob.N1)) if group == "dihedral" else class_structure(prob, group)
        seen = []
        print("   exact (rational, integer-arithmetic) certificates of the best distinct results:")
        for r in res:
            key = round(r["dlog"] * 1e6)
            if key in seen:
                continue
            seen.append(key)
            ev, ws = exact_value(a.n, cls, prob, r["c"])
            r["exact_dlog"] = ev; r["exact_weights"] = ws
            print(f"     float {r['dlog']*1e3:+.4f}e-3  ->  exact {ev*1e3:+.4f}e-3   weights {ws}")
            if len(seen) >= 3:
                break
    outdir = Path(__file__).resolve().parents[1] / "results"
    tag = ("_gdihedral" if group == "dihedral" else "_g" + "x".join(map(str, group))) if group else ""
    (outdir / f"exp052_n{a.n}{tag}_seed{a.seed}.json").write_text(json.dumps({"n": a.n, "group": (group if group == "dihedral" else list(group)) if group else None, "results": res[:10]}, indent=1))
