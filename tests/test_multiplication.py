"""Four-factor formula and reactivity, checked against course exercises."""

import pytest

from reactorphys import data
from reactorphys import multiplication as m


def test_u235_sphere():
    # pure U235: eps = p = f = 1, k_inf = eta; computed k_eff = 1.15374
    u = data.get("U235")
    eta = m.eta(2.43, 585, 585 + 98)
    k_inf = m.k_infinity(eta=eta)
    assert k_inf == pytest.approx(2.0813, rel=1e-4)
    assert m.non_leakage_probability(1.15374, k_inf) == pytest.approx(0.5543, rel=1e-3)
    assert u.eta == pytest.approx(2.43 * 582 / 681)


def test_reactivity_exercise_2():
    k = m.k_from_reactivity(m.from_pcm(-1000))
    assert k == pytest.approx(0.990099, rel=1e-6)
    assert m.non_leakage_probability(k, 1.2) == pytest.approx(0.8251, rel=1e-3)
    assert m.critical_leakage_limit(1.2) == pytest.approx(1 / 6)


def test_reactivity_exercise_3():
    assert m.to_pcm(m.reactivity(0.995)) == pytest.approx(-502.5, abs=0.1)
    k_inf = m.k_infinity(eps=1, p=1, f=1, eta=2.47 * 0.51)  # f*eta = nu * fissions/absorptions
    assert k_inf == pytest.approx(1.2597)
    assert 1 - m.non_leakage_probability(0.995, k_inf) == pytest.approx(0.210, abs=1e-3)


def test_thermal_utilization_homogenized_cell():
    # 1/3 fuel (Sigma_a = 0.625), 2/3 water (Sigma_a = 0.0221)
    f = m.thermal_utilization(0.625, 0.0221, volume_fuel=1 / 3, volumes_others=2 / 3)
    assert f == pytest.approx(0.934, abs=1e-3)


def test_reactivity_roundtrip_and_states():
    for k in (0.9, 1.0, 1.2):
        assert m.k_from_reactivity(m.reactivity(k)) == pytest.approx(k)
    beta = 0.0065
    assert m.state(-0.01, beta) == "subcritical"
    assert m.state(0.0, beta) == "critical"
    assert m.state(0.001, beta) == "delayed supercritical"
    assert m.state(0.007, beta) == "prompt supercritical"
    assert m.to_dollars(0.0065, beta) == pytest.approx(1.0)


def test_invalid_factors():
    with pytest.raises(ValueError):
        m.k_infinity(p=1.2)
    with pytest.raises(ValueError):
        m.non_leakage_probability(1.5, 1.2)
    with pytest.raises(ValueError):
        m.critical_leakage_limit(0.9)
