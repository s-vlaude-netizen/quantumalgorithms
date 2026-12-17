"""Tests for exp050 (random and Weaire-Phelan-perturbed foam search)."""
import numpy as np

from experiments.exp042_kelvin_problem import point_set
from experiments.exp050_random_foam_search import census, relax_start, screen_cost


def test_screen_cost_of_weaire_phelan_start():
    box, pts = point_set("a15")
    value, flat = screen_cost(pts, box)
    assert abs(flat - 5.2950) < 5e-4          # the flat A15 Voronoi foam
    assert value > flat                       # unequal Voronoi cell volumes are penalised


def test_census_of_a15_is_two_dodecahedra_and_six_tetrakaidecahedra():
    box, pts = point_set("a15")
    c = census({"points": pts.tolist(), "box": box.tolist()})
    assert c["faces_per_cell"] == {"12": 2, "14": 6}
    assert set(c["vertex_cells"]) == {"4"}


def test_relax_start_scale_invariant_and_recovers_weaire_phelan():
    box, pts = point_set("a15")
    small = {"points": (pts * 0.1).tolist(), "box": (box * 0.1).tolist()}   # unit-scale bug
    out = relax_start(small, levels=(1,))
    assert abs(out["relaxed"][0]["cost"] - 5.28884) < 1e-3
    assert out["relaxed"][0]["volume_error"] < 1e-4
