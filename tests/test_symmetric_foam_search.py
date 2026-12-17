"""exp053: the crystal-symmetric foam search (Laguerre cells, one weight per Wyckoff orbit)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import experiments.exp053_symmetric_foam_search as E
from experiments.exp042_kelvin_problem import flat_cost, periodic_voronoi


def spec(sg, positions):
    R, T = E.group_ops(sg)
    orbits = []
    for x in positions:
        x0 = np.array(x, float) % 1.0
        ops, N = E.orbit_data(x0, R, T)
        orbits.append({"x0": x0, "ops": ops, "N": N})
    return E.Spec(sg, orbits)


def record(sg, positions):
    sp = spec(sg, positions)
    value, det = E.Evaluator(sp).cost(np.zeros(sp.dim), detail=True)
    return dict(sg=sg, seed=0, cost=value, M=sp.M, nprim=sp.M / sp.centring, **det)


def test_kelvin_is_the_regular_truncated_octahedron():
    r = record(229, [(0, 0, 0)])
    assert abs(r["cost"] - (6 + 12 * np.sqrt(3)) / (8 * np.sqrt(2)) ** (2 / 3)) < 1e-12
    assert r["faces"] == [14]


def test_zero_weights_reproduce_the_voronoi_foam_and_tile_the_cell():
    sp = spec(223, [(0, 0, 0), (0.25, 0, 0.5)])
    ev = E.Evaluator(sp)
    box = E.build_box(sp.system, [], float(sp.M))
    xs = ev.positions(np.zeros(sp.dim))
    cells = ev.cells(box, ev.neighbours(box, xs, 90), np.zeros(sp.k))
    assert abs(float(np.dot(sp.mult, [c["V"] for c in cells])) - sp.M) < 1e-10      # the cells tile
    pts = np.vstack(xs) @ box
    reference = flat_cost(periodic_voronoi(pts, box))[0]                             # exp042, independent code
    mine = float(np.dot(sp.mult, [c["S"] for c in cells]) / sp.M) / (float(np.dot(sp.mult, [c["V"] for c in cells])) / sp.M) ** (2 / 3)
    assert abs(mine - reference) < 1e-9


def test_a15_equal_volume_laguerre_cost_and_its_power_diagram_foam():
    r = record(223, [(0, 0, 0), (0.25, 0, 0.5)])
    assert abs(r["cost"] - 5.296950417) < 1e-8 and r["faces"] == [12, 14] and r["volume_error"] < 1e-12
    foam = E.structure_foam(r)                       # independent route: lifted convex hull
    cost, measures = flat_cost(foam)
    assert abs(cost - r["cost"]) < 1e-9
    assert measures["vertex_cells"] == {4: 46}
    assert np.allclose(measures["volumes"], measures["volumes"].mean(), atol=1e-10)


def test_centred_group_is_reduced_to_the_primitive_cell():
    r = record(227, [(0, 0, 0), (5 / 8, 5 / 8, 5 / 8)])        # C15, 24 atoms in the conventional cell
    assert r["faces"] == [16, 12] and abs(r["cost"] - 5.327904) < 1e-5
    foam = E.structure_foam(r)
    assert len(foam["points"]) == 6
    assert abs(flat_cost(foam)[0] - r["cost"]) < 1e-9


def test_the_search_returns_a_good_structure_in_pm3n():
    rng = np.random.default_rng(10_000 * 223 + 4)    # seed that the first sweep solved
    sp = E.random_spec(223, rng)
    assert sp is not None
    best = None
    for _ in range(40):
        th = E.random_theta(sp, rng)
        if np.isfinite(E.Evaluator(sp).cost(th)):
            best = E.optimise(sp, th, 300)
            break
    assert best is not None and best[1] < 5.32
