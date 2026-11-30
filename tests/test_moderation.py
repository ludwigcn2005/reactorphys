import pytest

from reactorphys import moderation as mod


def test_alpha_and_xi():
    assert mod.alpha(1) == 0
    assert mod.xi(1) == 1.0
    assert mod.xi(2) == pytest.approx(0.725, abs=1e-3)
    assert mod.xi(12) == pytest.approx(0.158, abs=1e-3)
    assert mod.xi(238) == pytest.approx(2 / (238 + 2 / 3), rel=1e-2)


def test_collisions_to_thermalize():
    # 2 MeV -> 0.025 eV
    assert mod.collisions_to_slow_down(2e6, 0.025, A=1) == pytest.approx(18.2, abs=0.1)
    assert mod.collisions_to_slow_down(2e6, 0.025, A=12) == pytest.approx(115, abs=1)


def test_moderating_ratio_and_mixture():
    xi_water = mod.xi_mixture([(1, 2 * 20.0), (16, 3.8)])
    assert 0.9 < xi_water < 1.0
    assert mod.moderating_ratio(1.0, 1.465, 0.0221) == pytest.approx(66.3, rel=1e-2)


def test_invalid():
    with pytest.raises(ValueError):
        mod.collisions_to_slow_down(1.0, 2.0, A=1)
    with pytest.raises(ValueError):
        mod.collisions_to_slow_down(2.0, 1.0)
