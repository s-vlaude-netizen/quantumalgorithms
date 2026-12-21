"""Experiment 057 -- do the 24-cell structure of Result 108 and the 14-cell family of Result 105 share cell shapes?

Both foams are rebuilt from their census records with the shake seed of their lowest type (noise 0.002,
as in exp054_resolution_scan.py), the cells are classed by their face-size signature, and for every class the
neighbourhood is listed: how many faces of each size it has towards cells of each class.  A class with the same
neighbourhood in both foams is the same local environment, not only the same face count.

    python3 experiments/exp057_family_comparison.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import exp053_symmetric_foam_search as m          # noqa: E402
import exp054_resolution_scan as scan             # noqa: E402

CASES = {"24-cell structure (t4/94:110, seed 33)": ("t4/94:110", 33),
         "14-cell family (159:10, seed 150)": ("159:10", 150)}


def label(sizes):
    c = Counter(sizes)
    return " ".join(f"{k}^{c[k]}" for k in sorted(c))


def neighbourhoods(foam):
    sizes = [[] for _ in foam["points"]]
    for f in foam["faces"]:
        a, b = f["cells"]
        sizes[a].append(len(f["polygon"]))
        sizes[b].append(len(f["polygon"]))
    cls = [label(s) for s in sizes]
    members = defaultdict(list)
    for i, c in enumerate(cls):
        members[c].append(i)
    nb = defaultdict(Counter)
    for f in foam["faces"]:
        a, b = f["cells"]
        n = len(f["polygon"])
        nb[cls[a]][(cls[b], n)] += 1
        nb[cls[b]][(cls[a], n)] += 1
    out = {}
    for c, idx in members.items():
        out[c] = {"cells": len(idx), "faces": len(sizes[idx[0]]),
                  "neighbours_per_cell": {f"{k[0]} | face {k[1]}": v / len(idx) for k, v in sorted(nb[c].items())}}
    return out


def main():
    result = {}
    for name, (spec, seed) in CASES.items():
        foam = m.structure_foam(scan.load_record(spec), noise=0.002, seed=seed)
        result[name] = neighbourhoods(foam)
        print(name, len(foam["points"]), "cells")
        for c, v in sorted(result[name].items(), key=lambda t: -t[1]["faces"]):
            print(f"  class [{c}]  {v['cells']} cells, {v['faces']} faces")
            for k, n in v["neighbours_per_cell"].items():
                print(f"      {n:5.2f} x {k}")
    (ROOT / "results" / "exp057_family_comparison.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
