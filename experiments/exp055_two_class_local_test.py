"""Experiment 055 -- is the best two-class circulant a local minimum among ALL circulants?

exp053 finds, for each n, the best lattice whose Selling parameters live on two distance classes {+-a, +-b} of Z_{n+1} (weight 1 on a, w on
b, zero elsewhere).  A circulant lattice can use every distance class; this test adds a third class c with weight eps (eps = 1e-3, 1e-2, 0.1,
0.3, 1) to the exp053 optimum and records the change of f = log Iso.  A negative change would mean that a better circulant exists.  (The zero
weights are held at 1e-12, as in exp053.)  This is a local test only: it says nothing about other basins; exp052 (random starts over all
classes) is the global counterpart.

usage: python experiments/exp055_two_class_local_test.py --n 18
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

ZERO = 1e-12
EPS = (1e-3, 1e-2, 1e-1, 0.3, 1.0)


def run(n):
    root = Path(__file__).resolve().parents[1]
    res = json.loads((root / "results" / f"exp053_n{n}.json").read_text())["results"]
    best = [r for r in res if "exact" in r][0]
    a, b, w = best["a"], best["b"], float(Fraction(best["w_rational"]))
    prob = Problem(n); N1 = prob.N1
    dist = np.array([min((j - i) % N1, (i - j) % N1) for (i, j) in prob.pairs])

    def f_of(by_class):
        rho = np.full(len(prob.pairs), ZERO)
        for c, v in by_class.items():
            rho[dist == c] = v
        return prob.value(np.log(rho))

    base = {a: 1.0, b: w}
    f0 = f_of(base)
    out = {"n": n, "a": a, "b": b, "w": w, "dlog_two_class": f0 - prob.f_an(), "changes": {}}
    for c in sorted(set(dist.tolist())):
        if c in (a, b):
            continue
        out["changes"][str(c)] = {str(e): f_of({**base, c: e}) - f0 for e in EPS}
    out["min_change"] = min(v for row in out["changes"].values() for v in row.values())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, required=True)
    args = ap.parse_args()
    t0 = time.time()
    r = run(args.n)
    print(f"n={args.n}: two-class optimum a={r['a']} b={r['b']} w={r['w']:.6f}, dlog = {r['dlog_two_class']*1e3:+.6f}e-3")
    for c, row in r["changes"].items():
        print(f"   extra class {int(c):2d}: " + "  ".join(f"eps={float(e):g}:{d*1e3:+.4f}e-3" for e, d in row.items()))
    verdict = "no third class lowers f" if r["min_change"] > 0 else "A THIRD CLASS LOWERS f"
    print(f"smallest change {r['min_change']*1e3:+.5f}e-3 -> {verdict}   ({time.time()-t0:.0f} s)")
    (Path(__file__).resolve().parents[1] / "results" / f"exp055_n{args.n}.json").write_text(json.dumps(r, indent=1))
