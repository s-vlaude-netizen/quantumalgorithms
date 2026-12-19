"""exp055b: what a restart of the census optimiser costs, and what it finds, as a function of how many random starts it
chooses its start from (the ``best_of`` setting of ``exp053_symmetric_foam_search``).

The calibration of ``exp055_orbit_calibration`` reports the hit rate per restart.  A start chosen as the cheapest of N
random starts hits far more often, but it also stops being abandoned at the prescreen, so every restart runs to the end.
The number that decides which setting to use for a census is therefore CPU seconds per hit, which this script measures:
for each structure and each N it runs independent restarts and divides the CPU time (``time.process_time``, so a busy
machine does not distort it; drawing the N starts is included) by the number of restarts that reach the structure's
flat baseline cost to 1e-4.

    OMP_NUM_THREADS=1 python3 experiments/exp055_restart_efficiency.py --structures mu sigma chi C36 --best-of 1 20 150 \
        --restarts 24 --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import exp053_symmetric_foam_search as E          # noqa: E402
from experiments import exp055_orbit_calibration as C              # noqa: E402

CLIP = 3.0
PRESCREEN_EVALS, PRESCREEN, POLISH_ABOVE, MAXFEV = 250, 5.6, 5.45, 700


def one(args):
    """One restart of structure ``name`` from the cheapest of ``best`` random starts: (name, best, seed, cost, cpu s)."""
    name, best, seed = args
    E.use_clip(CLIP)
    t0 = time.process_time()
    ref = C.reference(name)
    combo = tuple(ref["combo"])
    rng = np.random.default_rng([seed, 99, best])
    cands = []
    for _ in range(60 * max(best, 1)):
        spec = E.spec_from_letters(ref["sg"], combo, rng)
        if spec is None:
            continue
        theta = E.random_theta(spec, rng)
        c = E.Evaluator(spec).cost(theta)
        if c < 20:
            cands.append((c, spec, theta))
            if len(cands) >= best:
                break
    cost = None
    if cands:
        _, spec, theta = min(cands, key=lambda x: x[0])
        res = E.optimise(spec, theta, MAXFEV, prescreen=(PRESCREEN_EVALS, PRESCREEN), polish_above=POLISH_ABOVE)
        cost = res[1] if res else None
    return name, best, seed, cost, time.process_time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", nargs="*", default=["mu", "sigma", "chi", "C36"])
    ap.add_argument("--best-of", type=int, nargs="*", default=[1, 20, 150])
    ap.add_argument("--restarts", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--out", default="exp055_restart_efficiency.json")
    a = ap.parse_args(argv)
    baseline = {n: C.reference(n)["baseline_flat_cost"] for n in a.structures}
    jobs = [(n, b, s) for n in a.structures for b in a.best_of for s in range(a.restarts)]
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs, chunksize=1)
    rows = {}
    for n in a.structures:
        base = baseline[n]
        for b in a.best_of:
            rs = [r for r in res if r[0] == n and r[1] == b]
            hits = sum(1 for r in rs if r[3] is not None and r[3] <= base + a.tol)
            cpu = sum(r[4] for r in rs)
            rows[f"{n}_b{b}"] = {"restarts": len(rs), "hits": hits, "cpu_s": round(cpu, 1),
                                 "cpu_per_restart": round(cpu / len(rs), 2),
                                 "cpu_per_hit": round(cpu / hits, 1) if hits else None,
                                 "above_5.5": sum(1 for r in rs if r[3] is None or r[3] > 5.5)}
            print(n, "best-of", b, rows[f"{n}_b{b}"], flush=True)
    out = {"settings": {"clip": CLIP, "prescreen_evals": PRESCREEN_EVALS, "prescreen": PRESCREEN,
                        "polish_above": POLISH_ABOVE, "maxfev": MAXFEV, "tol": a.tol, "restarts": a.restarts},
           "rows": rows}
    (Path(__file__).resolve().parents[1] / "results" / a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
