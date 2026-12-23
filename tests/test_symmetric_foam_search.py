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


def test_wyckoff_tables_agree_with_spglib_settings():
    """pyxtal's letters and the Hall settings chosen for them give the same multiplicity and free dimension."""
    rng = np.random.default_rng(0)
    for sg in (47, 86, 194, 201, 223, 227, 229):        # two-origin groups (86, 201, 227) and others
        R, T = E.group_ops(sg, E.HALL_PYXTAL[sg])
        for l in E.wyckoff_letters(sg):
            x0 = (l["tau"] + l["N"] @ rng.random(l["f"])) % 1.0 if l["f"] else l["tau"]
            ops, N = E.orbit_data(x0, R, T)
            assert len(ops) == l["mult"] and N.shape[1] == l["f"], (sg, l["letter"])


def test_orbit_combinations_use_fixed_positions_once():
    combos = E.orbit_combos(223, 3, 16)
    L = E.wyckoff_letters(223)
    assert all(not any(L[i]["f"] == 0 and c.count(i) > 1 for i in c) for c in combos)
    names = {tuple(sorted(f"{L[i]['mult']}{L[i]['letter']}" for i in c)) for c in combos}
    assert ("2a", "6c") in names and ("2a", "6b") in names          # A15 = 2a + 6c (and its shifted copy)


def test_census_recovers_the_known_structures(tmp_path, monkeypatch):
    """A15 (Pm-3n 2a+6c), C15 (Fd-3m 8a+16d), the Z phase (P6/mmm 2c+2e+3g) and Kelvin (Im-3m 2a)
    come out of the enumeration of Wyckoff-orbit combinations."""
    monkeypatch.setattr(E, "RAWE", tmp_path)
    targets = [(223, ["2a", "6c"], 5.296950417), (227, ["16d", "8a"], 5.327903886),
               (191, ["2c", "2e", "3g"], 5.3123), (229, ["2a"], 5.314739700)]
    for sg, want, cost in targets:
        L = E.wyckoff_letters(sg)
        hits = [(ci, c) for ci, c in enumerate(E.orbit_combos(sg, len(want), 16))
                if sorted(f"{L[i]['mult']}{L[i]['letter']}" for i in c) == sorted(want)]
        assert len(hits) == 1, (sg, want)
        ci, c = hits[0]
        r = E.census_job((sg, ci, c, 3, 5.6, 700, True))
        assert abs(r["cost"] - cost) < 2e-4, (sg, want, r.get("cost"))


def test_axis_ratio_range_is_set_by_the_clip():
    try:
        E.use_clip(1.1)
        b = E.build_box("hexagonal", [9.0], 1.0)
        assert 2.9 < b[2, 2] / np.linalg.norm(b[0]) < 3.01         # census v1: a ratio of 3 at most
        E.use_clip(3.0)
        b = E.build_box("hexagonal", [9.0], 1.0)
        assert b[2, 2] / np.linalg.norm(b[0]) > 15                  # census v2 reaches mu (5.4) and C36 (3.3) easily
        assert abs(np.linalg.det(b) - 1.0) < 1e-12
    finally:
        E.use_clip(1.1)


def test_census_job_with_best_of_starts_finds_weaire_phelan(tmp_path):
    """Pm-3n (223), orbits 6c and 2a: Weaire-Phelan; the start selection (best of several) and the settings are recorded."""
    import shutil
    tag = "test_best_of"
    folder = E.RESULTS_DIR / "raw" / f"exp053{tag}"
    shutil.rmtree(folder, ignore_errors=True)
    try:
        letters = E.wyckoff_letters(223)
        combo = tuple(sorted(i for i, t in enumerate(letters) if f"{t['mult']}{t['letter']}" in ("6c", "2a")))
        rec = E.census_job((223, 0, combo, 2, 5.6, 700, False, {"tag": tag, "seed": 1, "tries": 40, "clip": 3.0, "best_of": 8}))
        assert rec["clip"] == 3.0 and len(rec["restart_costs"]) == 2
        assert abs(rec["cost"] - 5.2969504) < 1e-6
    finally:
        E.use_clip(1.1)
        shutil.rmtree(folder, ignore_errors=True)


def test_angle_range_is_a_setting():
    try:
        E.use_clip(3.0, 60.0)
        b = E.build_box("monoclinic", [0.0, 0.0, 6.0], 1.0)
        beta = np.degrees(np.arccos(b[2] @ b[0] / (np.linalg.norm(b[2]) * np.linalg.norm(b[0]))))
        assert 149 < beta < 150.01
        E.use_clip(1.1)
        b = E.build_box("monoclinic", [0.0, 0.0, 6.0], 1.0)
        beta = np.degrees(np.arccos(b[2] @ b[0] / (np.linalg.norm(b[2]) * np.linalg.norm(b[0]))))
        assert 124 < beta < 125.01
    finally:
        E.use_clip(1.1)


def test_refine_cache_is_used_only_for_the_same_structure(tmp_path, monkeypatch):
    """The cache file is named by group and seed; another census pass may reuse the seed for another structure."""
    monkeypatch.setattr(E, "RAW2", tmp_path / "raw")
    calls = []

    def fake_refine(rec):
        calls.append(rec["cost"])
        return {"sg": rec["sg"], "seed": rec["seed"], "screen_cost": rec["cost"], "extrapolated": rec["cost"] - 1}

    monkeypatch.setattr(E, "refine", fake_refine)
    a = {"sg": 60, "seed": 14, "census": True, "cost": 5.32753}
    b = {"sg": 60, "seed": 14, "census": True, "cost": 5.33263}
    assert E.refine_job(a)["extrapolated"] == 5.32753 - 1
    assert E.refine_job(a)["extrapolated"] == 5.32753 - 1 and calls == [5.32753]      # cached
    out = E.refine_job(b)                                                           # same name, other structure
    assert out["screen_cost"] == 5.33263 and calls == [5.32753, 5.33263]
    assert (tmp_path / "raw" / "sg060_c14_screen5.32753.json").exists()             # the old result is kept


def test_basis_reduction_keeps_the_lattice_and_leaves_a_reduced_basis_alone():
    reduced = np.eye(3) * np.array([1.0, 1.1, 0.9])
    assert E.reduce_basis(reduced) is reduced
    skew = np.array([[1.0, 0.0, 0.0], [5.0, 1.1, 0.0], [7.0, 3.3, 0.9]])      # the same lattice, sheared
    out = E.reduce_basis(skew)
    assert abs(abs(np.linalg.det(out)) - abs(np.linalg.det(skew))) < 1e-9
    coefficients = out @ np.linalg.inv(skew)
    assert np.allclose(coefficients, np.round(coefficients), atol=1e-9)         # integer combinations only
    assert np.linalg.norm(out, axis=1).max() < 1.2                               # back to the orthogonal rows


def test_structure_foam_of_a_skewed_lattice_is_the_same_foam():
    """One body-centred cubic point per cell in a sheared basis: the diagram of the images within one lattice step
    of that basis lacks faces; ``structure_foam`` reduces the basis and gets Kelvin's truncated octahedron."""
    a = np.array([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]])
    skew = np.array([[1, 0, 0], [4, 1, 0], [5, 3, 1]]) @ a
    rec = dict(sg=1, seed=0, cost=(6 + 12 * np.sqrt(3)) / (8 * np.sqrt(2)) ** (2 / 3), box=skew.tolist(),
               positions=[[[0.0, 0.0, 0.0]]], weights=[0.0], hall=E.HALL_PYXTAL[1])
    foam = E.structure_foam(rec)
    value, measures = flat_cost(foam)
    assert abs(value - rec["cost"]) < 1e-6
    assert set(measures["vertex_cells"]) == {4}                                   # all vertices four-valent
    rec["cost"] = 5.0                                                             # a foam that cannot match
    try:
        E.structure_foam(rec)
    except ValueError as e:
        assert "flat cost" in str(e)
    else:
        raise AssertionError("a structure that does not reproduce its cost must not be returned")


def test_refine_goes_on_with_shaken_foams_when_the_exact_diagram_is_singular(monkeypatch):
    """Exactly cospherical sites make the power diagram singular; refine must not give up on such a structure."""
    rec = dict(sg=1, seed=3, cost=5.33, nprim=4.0)
    calls = []

    def fake_foam(r, noise=0.0, seed=0):
        calls.append((noise, seed))
        if noise == 0.0:
            raise np.linalg.LinAlgError("Singular matrix")
        if seed == 1:
            raise np.linalg.LinAlgError("Singular matrix")                  # one shake that does not build either
        return {"points": [0] * 4}

    monkeypatch.setattr(E, "structure_foam", fake_foam)
    monkeypatch.setattr(E, "_relax_levels", lambda foam, levels: ([{"level": 1, "cost": 5.31, "volume_error": 0.0}], 5.31))
    import experiments.exp042_kelvin_problem as K
    monkeypatch.setattr(K, "flat_cost", lambda foam: (5.33, {"vertex_cells": {4: 10}}))
    out = E.refine(rec)
    assert out["extrapolated"] == 5.31 and out["cells"] == 4
    assert [v["seed"] for v in out["variants"]] == [0, 2, 3] and len(out["shake_errors"]) == 1

    def always_singular(r, noise=0.0, seed=0):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(E, "structure_foam", always_singular)
    try:
        E.refine(rec)
    except RuntimeError as e:
        assert "no shake" in str(e)
    else:
        raise AssertionError("a structure that cannot be built at all must be an error")


# Imma (74), orbits 16h, 16j... (four orbits, 12 cells per primitive cell): a thin lattice, 1.1 x 3.4 x 3.7 in the primitive
# basis, with an equal-volume Laguerre cost of 5.34434 (census record, Result 111)
THIN_LATTICE_RECORD = dict(
    sg=74, hall=343, seed=602, cost=5.3443401532115224, nprim=12.0,
    box=[[3.363123739354, 0.0, 0.0], [0.0, 6.449477629056, 0.0], [0.0, 0.0, 1.106480728961]],
    weights=[0.0, 0.049411347909, -0.023679294707, 0.073394143526],
    positions=[
        [[0.0, 0.158867336232, 0.782220537191], [0.0, 0.841132663768, 0.217779462809], [0.0, 0.341132663768, 0.782220537191], [0.0, 0.658867336232, 0.217779462809], [0.5, 0.658867336232, 0.282220537191], [0.5, 0.341132663768, 0.717779462809], [0.5, 0.841132663768, 0.282220537191], [0.5, 0.158867336232, 0.717779462809]],
        [[0.25, 0.075695405124, 0.25], [0.75, 0.924304594876, 0.75], [0.75, 0.424304594876, 0.25], [0.25, 0.575695405124, 0.75], [0.25, 0.924304594876, 0.75], [0.75, 0.075695405124, 0.25], [0.75, 0.575695405124, 0.75], [0.25, 0.424304594876, 0.25]],
        [[0.25, 0.25, 0.25], [0.75, 0.75, 0.75], [0.75, 0.25, 0.25], [0.25, 0.75, 0.75]],
        [[0.0, 0.0, 0.5], [0.0, 0.5, 0.5], [0.5, 0.5, 0.0], [0.5, 0.0, 0.0]],
    ])


def test_a_thin_lattice_needs_more_than_one_step_of_images_and_gets_four_cells_at_every_vertex(monkeypatch):
    """With the images of one lattice step only, the diagram of this structure has vertices of three cells
    although its flat cost is right to 1e-4 (the missing faces are tiny); relaxing that mesh gave costs below the
    sphere's (Result 111).  ``structure_foam`` must raise the reach instead of accepting it."""
    rec = dict(THIN_LATTICE_RECORD)
    foam = E.structure_foam(rec, noise=2e-3, seed=0)
    value, measures = flat_cost(foam)
    assert set(measures["vertex_cells"]) == {4} and abs(value - rec["cost"]) < 1e-3
    import experiments.exp042_kelvin_problem as K
    real = K.periodic_voronoi
    monkeypatch.setattr(K, "periodic_voronoi", lambda points, box, **kw: real(points, box, **{**kw, "reach": 1}))
    try:
        E.structure_foam(rec, noise=2e-3, seed=0)
    except ValueError as e:
        assert "vertices of [3, 4] cells" in str(e)
    else:
        raise AssertionError("a diagram with vertices of two or three cells must not be returned")
