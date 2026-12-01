"""Experiment 056 -- circulant lattices started from every small support of distance classes.

exp052 starts L-BFGS from random weights on all distance classes of Z_{n+1}.  The best circulants found so far use two or three classes, and
a basin that uses few classes is small compared with the random starts (at n = 15 the three-class optimum was reached by 2 of 20 and 2 of 40
random starts).  Here every subset of `--support` distance classes is tried as a start: weight 1 on the subset, 1e-6 elsewhere (times a small
random factor), then L-BFGS over ALL class weights, so the support may grow or shrink.  Output: the distinct end values and the best
weights; `--certify` certifies the best three distinct ones exactly.

usage: python experiments/exp056_seeded_circulant_search.py --n 15 --support 3 [--antipodal] [--certify]
  --antipodal   only subsets that contain the antipodal class (n + 1 even), the one whose pairs have a single partner
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp050_first_kind_search_numpy import Problem, lbfgs  # noqa: E402
from experiments.exp052_circulant_scan import class_structure, exact_value  # noqa: E402


def class_distances(prob):
    """Circular distance of each class, in the order class_structure labels them (cyclic group Z_{n+1})."""
    N1 = prob.N1
    cls, ncl = class_structure(prob)
    dist = [None] * ncl
    for k, (i, j) in enumerate(prob.pairs):
        dist[cls[k]] = min((j - i) % N1, (i - j) % N1)
    return cls, ncl, dist


def run(n, support, antipodal, seed, floor=1e-6, maxit=300):
    prob = Problem(n); fa = prob.f_an()
    cls, ncl, dist = class_distances(prob)
    N1 = prob.N1
    anti = [c for c in range(ncl) if N1 % 2 == 0 and dist[c] == N1 // 2]
    rng = np.random.default_rng(seed)

    def fun(xc):
        f, g = prob.value_grad(xc[cls])
        return f, np.bincount(cls, weights=g, minlength=ncl)

    out = []
    for sub in itertools.combinations(range(ncl), support):
        if antipodal and not (anti and anti[0] in sub):
            continue
        x0 = np.log(np.full(ncl, floor)) + rng.normal(0, 0.1, ncl)
        for c in sub:
            x0[c] = rng.normal(0, 0.1)
        x, f, g, it = lbfgs(fun, x0, maxit=maxit)
        c = np.exp(x - x.max())
        out.append({"start_classes": sorted(int(dist[s]) for s in sub), "dlog": f - fa,
                    "c": [float(v) for v in c], "dist_of_class": [int(d) for d in dist],
                    "iterations": it, "gnorm": float(np.max(np.abs(g)))})
    out.sort(key=lambda r: r["dlog"])
    return out, prob, cls


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--support", type=int, default=3)
    ap.add_argument("--antipodal", action="store_true"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--certify", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    res, prob, cls = run(a.n, a.support, a.antipodal, a.seed)
    dd = res[0]["dist_of_class"]
    def show(r):
        return {int(d): round(w, 4) for d, w in zip(dd, r["c"]) if w > 1e-3}
    print(f"n={a.n} (Z_{a.n+1}), supports of size {a.support}{' with the antipodal class' if a.antipodal else ''}: {len(res)} starts, {time.time()-t0:.0f} s")
    print(f"   best log ratio vs A_n*: {res[0]['dlog']*1e3:+.4f}e-3  weights by distance: {show(res[0])}")
    seen = []
    for r in res:
        key = round(r["dlog"] * 1e6)
        if key in seen:
            continue
        seen.append(key)
        print(f"   end value {r['dlog']*1e3:+.4f}e-3  from start classes {r['start_classes']}  support {sorted(show(r))}")
        if len(seen) >= 6:
            break
    if a.certify:
        print("   exact certificates of the best distinct results:")
        done = []
        for r in res:
            key = round(r["dlog"] * 1e6)
            if key in done:
                continue
            done.append(key)
            ev, ws = exact_value(a.n, cls, prob, r["c"])
            r["exact_dlog"] = ev; r["exact_weights"] = ws
            print(f"     float {r['dlog']*1e3:+.4f}e-3 -> exact {ev*1e3:+.4f}e-3")
            if len(done) >= 3:
                break
    tag = f"_s{a.support}" + ("_anti" if a.antipodal else "")
    out = Path(__file__).resolve().parents[1] / "results" / f"exp056_n{a.n}{tag}.json"
    out.write_text(json.dumps({"n": a.n, "support": a.support, "antipodal": a.antipodal, "results": res[:12]}, indent=1))
