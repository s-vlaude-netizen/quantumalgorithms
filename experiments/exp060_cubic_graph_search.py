"""Experiment 060 -- search over cubic graphs with unit weights (the first-kind lattice of a cubic graph with every weight 1).

exp057/058 found that symmetric cubic graphs (Heawood, Moebius-Kantor, Pappus, Desargues) give the best lattices known for n = 13, 15, 17, 19.  Two tests of how special
they are among ALL cubic graphs on n + 1 vertices:
  --mode switches  : evaluate every single double-edge switch (ab, cd -> ac, bd or ad, bc) of a given graph and report the best and worst neighbour;
  --mode anneal    : simulated annealing over cubic graphs by random double-edge switches, from a random cubic graph.

usage: python experiments/exp060_cubic_graph_search.py --mode switches --graph haar:7:0,1,3
       python experiments/exp060_cubic_graph_search.py --mode anneal --n 13 --steps 3000 --seed 1
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp050_first_kind_search_numpy import Problem  # noqa: E402
from experiments.exp059_vertex_deleted import graph_edges  # noqa: E402

ZERO = 1e-12


class Evaluator:
    def __init__(self, n):
        self.prob = Problem(n); self.fa = self.prob.f_an()
        self.index = {p: i for i, p in enumerate(self.prob.pairs)}
        self.cache = {}

    def __call__(self, edges):
        key = frozenset(edges)
        if key not in self.cache:
            rho = np.full(len(self.prob.pairs), ZERO)
            for e in key:
                rho[self.index[e]] = 1.0
            self.cache[key] = self.prob.value(np.log(rho)) - self.fa
        return self.cache[key]


def connected(N, E):
    adj = {v: [] for v in range(N)}
    for u, v in E:
        adj[u].append(v); adj[v].append(u)
    seen = {0}; stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v); stack.append(v)
    return len(seen) == N


def norm(u, v):
    return (u, v) if u < v else (v, u)


def switches(E):
    """All double-edge switches of the simple graph with edge set E (as new edge sets)."""
    E = set(E)
    for (a, b), (c, d) in itertools.combinations(sorted(E), 2):
        if len({a, b, c, d}) < 4:
            continue
        for (x1, y1, x2, y2) in ((a, c, b, d), (a, d, b, c)):
            e1, e2 = norm(x1, y1), norm(x2, y2)
            if e1 in E or e2 in E:
                continue
            yield (E - {(a, b), (c, d)}) | {e1, e2}


def random_cubic(N, rng):
    while True:
        stubs = np.repeat(np.arange(N), 3); rng.shuffle(stubs)
        E = set(); ok = True
        for i in range(0, len(stubs), 2):
            u, v = int(stubs[i]), int(stubs[i + 1])
            if u == v or norm(u, v) in E:
                ok = False; break
            E.add(norm(u, v))
        if ok and connected(N, E):
            return E


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["switches", "anneal"], required=True)
    ap.add_argument("--graph", default=""); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--t0", type=float, default=0.3e-3, help="initial temperature (in units of f)")
    a = ap.parse_args()
    t0 = time.time()
    if a.mode == "switches":
        N, E = graph_edges(a.graph)
        n = N - 1
        ev = Evaluator(n)
        base = ev(E)
        vals = sorted(ev(E2) for E2 in switches(E) if connected(N, E2))
        print(f"{a.graph}: n = {n}, base {base*1e3:+.4f}e-3; {len(vals)} connected single switches: best {vals[0]*1e3:+.4f}e-3, median {vals[len(vals)//2]*1e3:+.4f}e-3, worst {vals[-1]*1e3:+.4f}e-3   [{time.time()-t0:.0f} s]")
        print(f"   neighbours better than the base: {sum(v < base - 1e-12 for v in vals)}")
    else:
        N = a.n + 1
        ev = Evaluator(a.n)
        rng = np.random.default_rng(a.seed)
        cur = random_cubic(N, rng); fcur = ev(cur)
        best, fbest = set(cur), fcur
        print(f"n={a.n}: annealing over cubic graphs on {N} vertices, start {fcur*1e3:+.4f}e-3", flush=True)
        for step in range(a.steps):
            T = a.t0 * (1 - step / a.steps) + 1e-6
            nb = None
            for _ in range(50):          # draw a random valid switch
                (p, q), (r, s) = rng.choice(len(cur), 2, replace=False), (0, 0)
                el = sorted(cur)
                (x, y), (z, w) = el[p], el[q]
                if len({x, y, z, w}) < 4:
                    continue
                pair = ((x, z, y, w), (x, w, y, z))[rng.integers(2)]
                e1, e2 = norm(pair[0], pair[1]), norm(pair[2], pair[3])
                if e1 in cur or e2 in cur:
                    continue
                cand = (cur - {(x, y), (z, w)}) | {e1, e2}
                if connected(N, cand):
                    nb = cand; break
            if nb is None:
                continue
            fn = ev(nb)
            if fn < fcur or rng.random() < math.exp(-(fn - fcur) / T):
                cur, fcur = nb, fn
                if fcur < fbest:
                    best, fbest = set(cur), fcur
            if step % 200 == 0:
                print(f"   step {step}: current {fcur*1e3:+.4f}e-3, best {fbest*1e3:+.4f}e-3, distinct graphs evaluated {len(ev.cache)}   [{time.time()-t0:.0f} s]", flush=True)
        print(f"n={a.n}: best found {fbest*1e3:+.4f}e-3 over {len(ev.cache)} distinct cubic graphs   [{time.time()-t0:.0f} s]")
        out = Path(__file__).resolve().parents[1] / "results" / f"exp060_n{a.n}_seed{a.seed}.json"
        out.write_text(json.dumps({"n": a.n, "steps": a.steps, "seed": a.seed, "best": fbest, "best_edges": sorted(best), "evaluated": len(ev.cache)}, indent=1))
