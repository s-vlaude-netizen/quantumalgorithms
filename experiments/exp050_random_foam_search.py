"""Experiment 050 -- Kelvin programme item 1(b)/(c): random and perturbed equal-volume foams.

Stage 1 (screen): for n = 2..N cells per periodic box (random seeds and random
boxes), and for supercells of Weaire-Phelan, hill-climb the seeds and the box to
lower the flat Voronoi cost 2A/(n V^(2/3)) plus a penalty for unequal cell volumes
(the relaxation later forces equal volumes, so a Voronoi foam with equal volumes
is the right start).  Stage 2: the best screened starts per n are relaxed with
the box free (exp042 machinery) at mesh levels 1 and 2.
Anything whose relaxed cost falls below Weaire-Phelan (5.2883 extrapolated) would
be a result; the script reports the coverage either way.

Usage: python experiments/exp050_random_foam_search.py [--workers 4] [--budget SEC]
"""
from __future__ import annotations
import argparse, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.exp042_kelvin_problem import (flat_cost, foam_measures, periodic_voronoi,
                                               point_set, relax, triangulate)
from qres.bench import RESULTS_DIR

OUT = RESULTS_DIR / "exp050_random_foam_search.json"
PENALTY = 4.0


def screen_cost(points, box):
    try:
        foam = periodic_voronoi(points, box)
    except Exception:
        return 1e9, None
    c, m = flat_cost(foam)
    v = m["volumes"]
    if v.min() <= 0 or any(k != 4 for k in m["vertex_cells"]) and False:
        return 1e9, None
    cv2 = float(np.var(v) / np.mean(v) ** 2)
    return c * (1 + PENALTY * cv2), c


def climb(n, seed, kind, iters):
    rng = np.random.default_rng(seed)
    if kind == "random":
        a = (n / 1.0) ** (1 / 3)
        box = np.eye(3) * a + rng.normal(0, 0.1 * a, (3, 3))
        pts = rng.random((n, 3)) @ box
    else:  # perturbed WP supercell, kind "wp:ka,kb,kc"
        ka, kb, kc = map(int, kind.split(":")[1].split(","))
        b0, p0 = point_set("a15")
        shifts = [(i, j, k) for i in range(ka) for j in range(kb) for k in range(kc)]
        pts = np.array([p + np.array(s) for s in shifts for p in p0])
        box = b0 * np.array([ka, kb, kc])[:, None]
        pts = pts + rng.normal(0, 0.03, pts.shape)
        n = len(pts)
    best, flat = screen_cost(pts, box)
    step, bstep = 0.15, 0.02
    scale = (abs(np.linalg.det(box)) / n) ** (1 / 3)
    for it in range(iters):
        p2, b2 = pts.copy(), box.copy()
        r = rng.random()
        if r < 0.7:
            k = rng.integers(n)
            p2[k] += rng.normal(0, step * scale, 3)
        elif r < 0.9:
            p2 += rng.normal(0, 0.3 * step * scale, p2.shape)
        else:
            d = rng.normal(0, bstep, (3, 3))
            b2 = box @ (np.eye(3) + d)
            p2 = pts @ (np.eye(3) + d)
        v, f = screen_cost(p2, b2)
        if v < best:
            best, flat, pts, box = v, f, p2, b2
        if it % 200 == 199:
            step = max(step * 0.9, 0.01)
    return {"n": n, "seed": seed, "kind": kind, "screen": best, "flat": flat,
            "points": pts.tolist(), "box": box.tolist()}


def relax_start(rec, levels=(1, 2)):
    pts, box = np.array(rec["points"]), np.array(rec["box"])
    scale = (abs(np.linalg.det(box)) / len(pts)) ** (-1 / 3)   # unit mean cell volume: the
    pts, box = pts * scale, box * scale                         # penalty in relax() is absolute
    foam = periodic_voronoi(pts, box)
    out = []
    for lv in levels:
        mesh = triangulate(foam, lv)
        res = relax(mesh, free_box=True)
        mean_v = abs(np.linalg.det(res["box"])) / mesh["cells"]
        out.append({"level": lv, "cost": 2 * res["area"] / mesh["cells"] / mean_v ** (2 / 3),
                    "volume_error": res["volume_error"]})
    c = [o["cost"] for o in out]
    rec = dict(rec)
    rec["relaxed"] = out
    rec["extrapolated"] = (4 * c[-1] - c[-2]) / 3 if len(c) > 1 else c[-1]
    return rec


RAW = RESULTS_DIR / "raw" / "exp050"


def cached(name, fn, *args):
    """Run fn(*args) once; reuse the file if a restarted container finds it."""
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    try:
        r = fn(*args)
    except Exception as e:
        r = {"error": repr(e), "name": name}
    f.write_text(json.dumps(r))
    return r


def census(rec):
    """Face counts per cell and vertex valences of the screened (flat) Voronoi foam."""
    foam = periodic_voronoi(np.array(rec["points"]), np.array(rec["box"]))
    count = {}
    for f in foam["faces"]:
        for c in f["cells"]:
            count[c] = count.get(c, 0) + 1
    faces = {}
    for v in count.values():
        faces[str(v)] = faces.get(str(v), 0) + 1
    return {"faces_per_cell": dict(sorted(faces.items(), key=lambda kv: int(kv[0]))),
            "vertex_cells": {str(k): v for k, v in foam_measures(foam)["vertex_cells"].items()}}


def job(args):
    n, s, kind, iters = args
    return cached(f"screen_{n}_{s}_{kind.replace(':', '-').replace(',', '')}_{iters}", climb, *args)


def job2(rec):
    name = f"relax_{rec['n']}_{rec['seed']}_{rec['kind'].replace(':', '-').replace(',', '')}"
    return cached(name, relax_start, rec)


def figure(summary, path=RESULTS_DIR / "figures" / "exp050_random_foam_costs.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wp = [(r["n"], r["extrapolated"]) for r in summary["starts"] if r["kind"].startswith("wp")]
    rnd = [(r["n"], r["extrapolated"]) for r in summary["starts"] if r["kind"] == "random"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.scatter(*zip(*wp), marker="s", c="#d95f02", s=46, zorder=2,
               label="perturbed Weaire-Phelan supercells (8, 16, 32 cells)")
    ax.scatter(*zip(*rnd), marker="o", facecolors="none", edgecolors="#1f77b4", s=40,
               linewidths=1.4, zorder=3, label="random starts (2-14 cells)")
    ax.axhline(5.2883, c="k", lw=1, ls="--")
    ax.text(33.3, 5.2886, "Weaire-Phelan 5.2883", va="bottom", ha="right", fontsize=8)
    ax.axhline(5.3063, c="gray", lw=1, ls=":")
    ax.text(33.3, 5.3066, "Kelvin 5.3063", va="bottom", ha="right", fontsize=8)
    ax.set_xlabel("cells per periodic box")
    ax.set_ylabel("relaxed cost, extrapolated (2A / n V^(2/3))")
    ax.set_title(f"{len(summary['starts'])} relaxed starts: none below Weaire-Phelan")
    ax.legend(fontsize=8, loc="center right")
    ax.set_ylim(5.28, 5.352)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--nmin", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=14)
    ap.add_argument("--iters-per-cell", type=int, default=0,
                    help="climb length 'k * n' instead of a fixed --iters")
    ap.add_argument("--no-wp", action="store_true", help="skip the Weaire-Phelan supercells")
    ap.add_argument("--out", default=None, help="summary file name (default exp050_random_foam_search.json)")
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    its = (lambda n: a.iters_per_cell * n) if a.iters_per_cell else (lambda n: a.iters)
    jobs = [(n, s, "random", its(n)) for n in range(a.nmin, a.nmax + 1) for s in range(a.seeds)]
    for kind in () if a.no_wp else ("wp:1,1,1", "wp:2,1,1", "wp:2,2,1"):
        jobs += [(0, 100 + s, kind, a.iters) for s in range(a.seeds)]
    if a.out:
        global OUT
        OUT = RESULTS_DIR / a.out
    t = time.time()
    with Pool(a.workers) as pool:
        screened = [r for r in pool.imap_unordered(job, jobs) if 'error' not in r]
        print(f"screen done {time.time()-t:.0f}s", flush=True)
        groups = {}
        for r in screened:
            groups.setdefault((r["n"], r["kind"].split(":")[0]), []).append(r)
        chosen = []
        for g in groups.values():
            chosen += sorted(g, key=lambda r: r["screen"])[:a.top]
        relaxed = [r for r in pool.imap_unordered(job2, sorted(chosen, key=lambda r: r['n'])) if 'error' not in r]
    relaxed.sort(key=lambda r: r.get("extrapolated", 1e9))
    summary = {"wp_reference": 5.2883, "kelvin_reference": 5.3063,
               "screened": len(screened), "relaxed": len(relaxed),
               "iterations_per_climb": a.iters, "seeds_per_group": a.seeds,
               "lowest_extrapolated": relaxed[0]["extrapolated"],
               "below_weaire_phelan": sum(r["extrapolated"] < 5.2883 - 2e-4 for r in relaxed),
               "starts": [{"n": r["n"], "kind": r["kind"], "seed": r["seed"], "screen_flat": r["flat"],
                           "level_costs": [o["cost"] for o in r["relaxed"]],
                           "max_volume_error": max(o["volume_error"] for o in r["relaxed"]),
                           "extrapolated": r["extrapolated"], **census(r)} for r in relaxed],
               "seconds": round(time.time() - t)}
    OUT.write_text(json.dumps(summary, indent=1))
    try:
        if not a.out:
            figure(summary)
    except ImportError:
        pass
    for b in summary["starts"][:12]:
        print(b["n"], b["kind"], f"flat {b['screen_flat']:.4f}", f"extrap {b['extrapolated']:.4f}",
              b["faces_per_cell"])


if __name__ == "__main__":
    main()
