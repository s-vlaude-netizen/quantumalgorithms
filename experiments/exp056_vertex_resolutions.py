"""Exp 056 - resolving the degenerate vertices of a census structure, and relaxing it with curved faces.

A Laguerre foam whose sites sit on special positions can have vertices where more than four cells meet
(Result 108: the 24-cell structure of P4_2/mbc has eight vertices of five cells).  A foam with such a
vertex is not a Plateau foam, and the curved relaxation cannot start there.  The sites are shaken by a small
random displacement, which splits every such vertex into vertices of four cells in one of several ways; each
way is a different topology with its own relaxed cost.  This script relaxes many shaken copies of one census
record and, for the cheapest, repeats the relaxation at finer mesh levels.

    python3 experiments/exp056_vertex_resolutions.py --record results/exp056_p42mbc_24cell_record.json \
        --amps 1e-3 2e-3 5e-3 --seeds 4 5 6 7 8 9 10 11 --levels 1 2 --workers 2 --out exp056_vertex_resolutions.json
    python3 experiments/exp056_vertex_resolutions.py --record ... --amps 1e-3 --seeds 7 --levels 1 2 3 --out ...

Costs are the mean cell surface over the mean cell volume to the power 2/3, lattice free, extrapolated from the
two finest levels with the h^2 rule (4 c_fine - c_coarse) / 3 as in Result 105.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import experiments.exp053_symmetric_foam_search as E          # noqa: E402
from experiments.exp042_kelvin_problem import flat_cost, relax, triangulate   # noqa: E402

_REC = None


def relax_levels(foam, levels):
    """Relax at each mesh level; costs, volume errors, boxes and the cumulative seconds."""
    out, t0 = [], time.time()
    for lv in levels:
        mesh = triangulate(foam, lv)
        res = relax(mesh, free_box=True)
        mean_v = abs(np.linalg.det(res["box"])) / mesh["cells"]
        out.append({"level": lv, "cost": float(2 * res["area"] / mesh["cells"] / mean_v ** (2 / 3)),
                    "volume_error": float(res["volume_error"]), "box": np.asarray(res["box"]).tolist(),
                    "seconds": round(time.time() - t0, 1)})
    return out


def extrapolate(levels):
    c = [x["cost"] for x in levels]
    return float((4 * c[-1] - c[-2]) / 3) if len(c) > 1 else c[0]


def one(job):
    amp, sd, levels = job
    try:
        foam = E.structure_foam(_REC, noise=amp, seed=sd)
        vv = {str(k): v for k, v in flat_cost(foam)[1]["vertex_cells"].items()}
        lev = relax_levels(foam, levels)
        return {"amp": amp, "seed": sd, "vertex_cells": vv, "levels": lev, "extrapolated": extrapolate(lev)}
    except Exception as e:                                       # a singular relaxation is a result, not a crash
        return {"amp": amp, "seed": sd, "error": repr(e)}


def _init(rec):
    global _REC
    _REC = rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help="a census record (json with box, positions, weights, sg)")
    ap.add_argument("--amps", type=float, nargs="+", default=[1e-3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="exp056_vertex_resolutions.json")
    a = ap.parse_args()
    rec = json.loads(Path(a.record).read_text())
    jobs = [(amp, sd, tuple(a.levels)) for amp in a.amps for sd in a.seeds]
    with Pool(a.workers, initializer=_init, initargs=(rec,)) as pool:
        res = pool.map(one, jobs, chunksize=1)
    ok = sorted((r for r in res if "extrapolated" in r), key=lambda r: r["extrapolated"])
    values = {}
    for r in ok:
        values.setdefault(round(r["extrapolated"], 4), []).append((r["amp"], r["seed"]))
    out = {"record": {"sg": rec["sg"], "letters": rec["letters"], "flat_cost": rec["cost"], "mult": rec["mult"],
                      "box": rec["box"]},
           "levels": list(a.levels), "variants": res,
           "distinct_extrapolated": {str(k): len(v) for k, v in sorted(values.items())},
           "lowest": ok[0]["extrapolated"] if ok else None}
    (ROOT / "results" / a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "variants"}, indent=1))


if __name__ == "__main__":
    main()
