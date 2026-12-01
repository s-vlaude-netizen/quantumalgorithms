"""Experiment 059 -- even n: start from a cubic graph on n + 2 vertices, delete one vertex, and optimise ALL pair weights (L-BFGS).

exp057/exp058 give the best first-kind lattices found at odd n from cubic graphs on n + 1 vertices (Heawood, Moebius-Kantor, Pappus, Desargues, ...).  A cubic graph
has an even number of vertices, so for even n (odd n + 1) this cannot be used directly.  Here the lattice of the cubic graph on n + 2 vertices with one vertex deleted
(three vertices of degree 2 remain), with weight 1 on its edges and eps on every other pair, is the start of an L-BFGS run over all n(n+1)/2 weights.

usage: python experiments/exp059_vertex_deleted.py --graph haar:7:0,1,3 [--trials 3] [--sigma 0.1]
   graphs: haar:<m>:<d1,d2,..>  (cyclic Haar graph H(Z_m, D)),   gp:<m>:<k>  (generalized Petersen graph),   haar33  (Haar graph over Z_3 x Z_3, the Pappus graph)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp050_first_kind_search_numpy import Problem, lbfgs  # noqa: E402
from experiments.exp057_haar_scan import haar_edges_group  # noqa: E402
from experiments.exp058_gp_scan import gp_edges  # noqa: E402


def graph_edges(spec):
    kind, *rest = spec.split(":")
    if kind == "haar":
        m = int(rest[0]); D = [(int(d),) for d in rest[1].split(",")]
        return 2 * m, haar_edges_group((m,), D)
    if kind == "gp":
        m, k = int(rest[0]), int(rest[1])
        return 2 * m, gp_edges(m, k)
    if kind == "haar33":
        return 18, haar_edges_group((3, 3), [(0, 0), (1, 0), (0, 1)])
    if kind == "json":       # json:<path>[:<index>]  edges of "best_edges" (or of class number <index> in "class_list") of a results file
        d = json.loads(Path(":".join(rest[:1]) if len(rest) < 2 or not rest[1].isdigit() else rest[0]).read_text())
        if len(rest) > 1 and rest[1].isdigit():
            edges = d["class_list"][int(rest[1])]["edges"]
        else:
            edges = d["best_edges"]
        E = {(min(u, v), max(u, v)) for u, v in edges}
        return 1 + max(max(e) for e in E), E
    raise ValueError(spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True); ap.add_argument("--delete", type=int, default=0)
    ap.add_argument("--trials", type=int, default=3); ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    N, E = graph_edges(a.graph)
    n = N - 2                                   # N - 1 vertices remain, so the dimension is N - 2
    keep = [v for v in range(N) if v != a.delete]
    relabel = {v: i for i, v in enumerate(keep)}
    E2 = {(min(relabel[u], relabel[v]), max(relabel[u], relabel[v])) for (u, v) in E if a.delete not in (u, v)}
    prob = Problem(n); fa = prob.f_an()
    index = {p: i for i, p in enumerate(prob.pairs)}
    base = np.full(len(prob.pairs), a.eps)
    for e in E2:
        base[index[e]] = 1.0
    f0 = prob.value(np.log(base)) - fa
    print(f"{a.graph} minus vertex {a.delete}: n = {n}, {len(E2)} edges; start value {f0*1e3:+.4f}e-3", flush=True)
    rng = np.random.default_rng(a.seed)
    out = []
    t0 = time.time()
    for t in range(a.trials):
        x0 = np.log(base) + (rng.normal(0, a.sigma, len(base)) if t else 0.0)
        x, f, g, it = lbfgs(prob.value_grad, x0, maxit=400)
        w = np.exp(x); w /= w.max()
        out.append({"trial": t, "dlog": f - fa, "iterations": it, "n_weights_above_5pct": int((w > 0.05).sum())})
        print(f"   trial {t}: ends at {(f-fa)*1e3:+.4f}e-3 after {it} iterations, {int((w > 0.05).sum())} weights above 5% of the largest   [{time.time()-t0:.0f} s]", flush=True)
    tag = a.graph.replace(":", "_").replace(",", "-").replace("/", "_")
    (Path(__file__).resolve().parents[1] / "results" / f"exp059_{tag}_del{a.delete}.json").write_text(json.dumps({"graph": a.graph, "n": n, "start": f0, "trials": out}, indent=1))
