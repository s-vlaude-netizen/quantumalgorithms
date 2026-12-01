"""Experiment 063 -- all cubic graphs of girth >= 6 on n + 1 vertices, unit weights, by a random walk of double-edge switches.

The best unit-weight cubic graphs found by exp057/058/060 have girth 6 (Heawood, Moebius-Kantor, Pappus, Desargues, and the better 18-vertex graph found by annealing in exp060).
The connected cubic graphs of girth >= 6 are few: 1, 1, 5, 32, 385 on 14, 16, 18, 20, 22 vertices (counts quoted from memory; the walk reports how many distinct classes it finds).
This walks over them (switch moves that keep the graph simple, connected and of girth >= 6) starting from a given graph, evaluates the lattice of every new isomorphism class
(identified by the adjacency spectrum, rounded to 6 decimals; cospectral classes would be merged, which the report flags by comparing counts) and reports the values.

usage: python experiments/exp063_girth6_cubic.py --graph gp:10:3 --steps 20000 [--seed 1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp059_vertex_deleted import graph_edges  # noqa: E402
from experiments.exp060_cubic_graph_search import Evaluator, connected, norm  # noqa: E402


def dist_without(adj, u, v, limit):
    """Length of a shortest u-v path that does not use the edge (u, v) itself, or limit + 1 if longer than limit."""
    seen = {u: 0}; q = deque([u])
    while q:
        x = q.popleft()
        if seen[x] >= limit:
            continue
        for y in adj[x]:
            if x == u and y == v:
                continue
            if y not in seen:
                seen[y] = seen[x] + 1
                if y == v:
                    return seen[y]
                q.append(y)
    return limit + 1


def girth_at_least_through(adj, edges, g):
    """True if no cycle of length < g passes through any of the given edges."""
    for (u, v) in edges:
        if dist_without(adj, u, v, g - 2) <= g - 2:
            return False
    return True


def full_girth_at_least(adj, g):
    """True if the whole graph has no cycle of length < g."""
    return all(girth_at_least_through(adj, [(u, v) for v in adj[u] if u < v], g) for u in adj)


def adjacency(N, E):
    adj = {v: set() for v in range(N)}
    for u, v in E:
        adj[u].add(v); adj[v].add(u)
    return adj


def spectrum_key(N, E):
    A = np.zeros((N, N))
    for u, v in E:
        A[u, v] = A[v, u] = 1
    return tuple(np.round(np.linalg.eigvalsh(A), 6))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True); ap.add_argument("--steps", type=int, default=5000); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--move-girth", type=int, default=6, help="moves must keep girth >= this (5 lets the walk pass through girth-5 graphs; only girth >= 6 graphs are evaluated)")
    ap.add_argument("--load", action="append", default=[], help="result JSON(s) of earlier runs whose classes are loaded (not re-evaluated) and used as restart points")
    ap.add_argument("--restart", type=int, default=0, help="every this many steps jump to a random known class (0 = never)")
    a = ap.parse_args()
    N, E = graph_edges(a.graph)
    n = N - 1
    ev = Evaluator(n)
    rng = np.random.default_rng(a.seed)
    cur = set(E)
    classes = {}                                  # spectrum key -> (value, one edge set)
    t0 = time.time()
    def record(Eset):
        if not full_girth_at_least(adjacency(N, Eset), 6):
            return False
        k = spectrum_key(N, Eset)
        if k not in classes:
            classes[k] = (ev(Eset), sorted(Eset))
            return True
        return False
    for fn in a.load:
        d = json.loads(Path(fn).read_text())
        assert d["n"] == n
        for c in d["class_list"]:
            Eset = {tuple(e) for e in c["edges"]}
            k = spectrum_key(N, Eset)
            if k not in classes:
                classes[k] = (c["value"], sorted(Eset))
    record(cur)
    print(f"n={n}: walk over cubic graphs of girth >= 6 on {N} vertices from {a.graph}, {a.steps} steps", flush=True)
    last_new = 0
    for step in range(a.steps):
        if a.restart and step and step % a.restart == 0:
            keys = sorted(classes)
            cur = {tuple(e) for e in classes[keys[rng.integers(len(keys))]][1]}
        el = sorted(cur)
        for _ in range(100):
            p, q = rng.choice(len(el), 2, replace=False)
            (x, y), (z, w) = el[p], el[q]
            if len({x, y, z, w}) < 4:
                continue
            pair = ((x, z, y, w), (x, w, y, z))[rng.integers(2)]
            e1, e2 = norm(pair[0], pair[1]), norm(pair[2], pair[3])
            if e1 in cur or e2 in cur:
                continue
            cand = (cur - {(x, y), (z, w)}) | {e1, e2}
            adj = adjacency(N, cand)
            if girth_at_least_through(adj, (e1, e2), a.move_girth) and connected(N, cand):
                cur = cand
                if record(cur):
                    last_new = step
                    print(f"   step {step}: new class #{len(classes)}, value {classes[spectrum_key(N, cur)][0]*1e3:+.4f}e-3   [{time.time()-t0:.0f} s]", flush=True)
                break
    vals = sorted((v, k) for k, (v, _) in classes.items())
    print(f"{len(classes)} spectrum classes of girth >= 6 cubic graphs found (last new one at step {last_new} of {a.steps}); values (1e-3), best first:")
    print("   " + ", ".join(f"{v*1e3:+.4f}" for v, _ in vals))
    best_key = vals[0][1]
    out = Path(__file__).resolve().parents[1] / "results" / f"exp063_n{n}_seed{a.seed}{'_mg' + str(a.move_girth) if a.move_girth != 6 else ''}.json"
    out.write_text(json.dumps({"n": n, "start": a.graph, "steps": a.steps, "classes": len(classes), "last_new_step": last_new,
                               "values": [v for v, _ in vals], "best_edges": classes[best_key][1],
                               "class_list": [{"value": classes[k][0], "edges": classes[k][1]} for _, k in vals]}, indent=1))
