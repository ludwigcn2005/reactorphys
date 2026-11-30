"""Checks against hand-solved course exercises (cross sections, mean free paths)."""

import math

import pytest

from reactorphys import Material, Nuclide
from reactorphys.materials import atom_to_mass_enrichment, mass_to_atom_enrichment, number_density


def test_number_density_uo2():
    # 10.6 g/cm3 of UO2 enriched 4.5 % in atoms: about 2.365e22 molecules/cm3
    fuel = Material.uo2(0.045)
    assert fuel.formula_density == pytest.approx(2.365e22, rel=1e-3)
    n = fuel.number_densities()
    assert n["U235"] == pytest.approx(1.064e21, rel=1e-3)
    assert n["O16"] == pytest.approx(2 * fuel.formula_density)


def test_uo2_macroscopic_cross_sections():
    fuel = Material.uo2(0.045)
    assert fuel.macro_xs("a") == pytest.approx(0.786, rel=2e-3)
    assert fuel.macro_xs("f") == pytest.approx(0.619, rel=2e-3)
    # 0.396 /cm in the exercise (sigma_s,O = 3.8 b); the default table uses 3.76 b
    assert fuel.macro_xs("s") == pytest.approx(0.3935, rel=1e-3)
    assert fuel.mean_free_path("a") == pytest.approx(1.27, rel=5e-3)


def test_water_with_course_data():
    # exercise data: sigma_a,H = 0.33 b, sigma_s,H = 20 b, sigma_a,O = 2.7e-4 b, sigma_s,O = 3.8 b
    h = Nuclide("H", 1.0, sigma_a=0.33, sigma_s=20.0)
    o = Nuclide("O", 16.0, sigma_a=2.7e-4, sigma_s=3.8)
    water = Material.from_formula(1.0, {h: 2, o: 1})
    assert water.macro_xs("a") == pytest.approx(0.0221, rel=5e-3)
    assert water.macro_xs("s") == pytest.approx(1.465, rel=2e-3)
    assert water.mean_free_path("t") == pytest.approx(0.672, rel=3e-3)
    assert water.macro_xs("s") / water.macro_xs("a") == pytest.approx(66.3, rel=5e-3)


@pytest.mark.parametrize(
    "name, density, formula, sigma_t",
    [
        ("H2O", 0.998, {"H": 2, "O": 1}, 2.168),
        ("D2O", 1.105, {"D": 2, "O": 1}, 0.407),
        ("Be", 1.85, {"Be": 1}, 0.784),
        ("BeO", 3.01, {"Be": 1, "O": 1}, 0.732),
        ("C", 1.6, {"C": 1}, 0.396),
    ],
)
def test_moderators_exercise(name, density, formula, sigma_t):
    # table of the "fission" exercise sheet (sigma_s,H = 30.3 b there)
    table = {
        "H": Nuclide("H", 1.00794, 0.322, 30.3),
        "D": Nuclide("D", 2.01410, 0.00051, 4.25),
        "Be": Nuclide("Be", 9.01218, 0.0076, 6.34),
        "C": Nuclide("C", 12.0107, 0.00337, 4.94),
        "O": Nuclide("O", 15.9994, 0.000191, 3.76),
    }
    mat = Material.from_formula(density, {table[k]: v for k, v in formula.items()})
    assert mat.macro_xs("t") == pytest.approx(sigma_t, rel=3e-3)


def test_infinite_mean_free_path_without_reaction():
    water = Material.from_formula(1.0, {"H1": 2, "O16": 1})
    assert math.isinf(water.mean_free_path("f"))


def test_enrichment_conversions_roundtrip():
    w = atom_to_mass_enrichment(0.045)
    assert w < 0.045
    assert mass_to_atom_enrichment(w) == pytest.approx(0.045)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        number_density(-1, 18)
    with pytest.raises(KeyError):
        Material.from_formula(1.0, {"Unobtainium": 1})
    with pytest.raises(ValueError):
        Material.uo2(1.5)
    with pytest.raises(ValueError):
        Material.uo2(0.03).macro_xs("x")
