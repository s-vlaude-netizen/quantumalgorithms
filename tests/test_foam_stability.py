"""exp051: the symmetry-breaking noise keeps the Voronoi topology, so the stability test compares
like with like (Result 103)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.exp050_random_foam_search import census
from experiments.exp051_foam_stability import start


def test_noise_keeps_the_face_census_and_doubling_doubles_it():
    base = census(start("A15", 1, 0.0, 0))
    assert base["faces_per_cell"] == {"12": 2, "14": 6}
    for sc in (1, 2):
        c = census(start("A15", sc, 0.03, 0))
        assert c["faces_per_cell"] == {k: v * sc for k, v in base["faces_per_cell"].items()}
        assert set(c["vertex_cells"]) == {"4"}


def test_kelvin_start_is_the_two_cell_bcc_truncated_octahedron():
    c = census(start("Kelvin", 1, 0.0, 0))
    assert c["faces_per_cell"] == {"14": 2}
    assert c["vertex_cells"] == {"4": 12}
