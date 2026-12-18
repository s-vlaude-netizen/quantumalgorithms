"""exp055: the calibration of the orbit-combination search on the Frank-Kasper structures."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import experiments.exp055_orbit_calibration as C


def test_reference_orbits_of_the_frank_kasper_structures():
    expected = {"A15": (223, 2, 8), "Z": (191, 3, 7), "C14": (194, 3, 12), "chi": (217, 4, 29), "sigma": (136, 5, 30)}
    for name, (sg, orbits, cells) in expected.items():
        r = C.reference(name)
        assert (r["sg"], r["orbits"], r["cells"]) == (sg, orbits, cells), name
        assert r["nprim"] == cells
    assert C.reference("sigma")["letters"] == ["8j", "8i", "8i", "4f", "2a"]


def test_adaptive_pass_follows_the_census_stopping_rule():
    assert C.adaptive_pass([5.3, 5.3005, 5.2]) == 5.3                  # the two best agree: stop, the third is never run
    assert C.adaptive_pass([None, 5.9, 5.8, 5.7, 5.31]) == 5.7         # three starts all above the prescreen cost
    assert C.adaptive_pass([5.4, 5.7, 5.30, 5.3004, 5.1]) == 5.30      # two agree at the fourth restart
    assert C.adaptive_pass([None, None]) is None
