"""Point kinetics, checked against the hand-solved one-group exercises."""

import numpy as np
import pytest

from reactorphys import PointKinetics
from reactorphys.kinetics import asymptotic_rate_approx, prompt_jump, prompt_period

BETA, LAM = 0.0065, 0.08


def test_course_exercise_positive_step():
    # rho = +100 pcm at t = 10 s, Lambda = 1e-5 s, n(0) = 10
    pk = PointKinetics.one_group(BETA, LAM, 1e-5)
    rho = 0.001
    assert prompt_jump(rho, BETA) == pytest.approx(1.1818, rel=1e-4)
    assert pk.asymptotic_rate(rho) == pytest.approx(0.014543, rel=1e-4)
    assert asymptotic_rate_approx(rho, BETA, LAM) == pytest.approx(0.014545, rel=1e-4)
    assert pk.period(rho) == pytest.approx(68.76, rel=1e-3)
    n = pk.step_response(rho, [0.0, 10.0, 30.0], n0=10, t0=10.0)
    assert n[0] == pytest.approx(10)
    assert n[2] == pytest.approx(15.808, rel=1e-4)


def test_practice_negative_step():
    # rho = -300 pcm at t = 5 s, Lambda = 2e-5 s, n(0) = 1000
    pk = PointKinetics.one_group(BETA, LAM, 2e-5)
    rho = -0.003
    assert prompt_jump(rho, BETA) == pytest.approx(0.6842, rel=1e-4)
    assert pk.period(rho) == pytest.approx(-39.59, rel=1e-3)
    assert pk.step_response(rho, [65.0], n0=1000, t0=5.0)[0] == pytest.approx(150.3, rel=1e-3)


def test_scram_period_limited_by_slowest_group():
    pk = PointKinetics.one_group(BETA, LAM, 2e-5)
    assert pk.period(-0.05) == pytest.approx(-14.1, rel=2e-3)
    assert pk.period(-10.0) > -1 / LAM - 0.1  # never faster than -1/lambda
    six = PointKinetics.u235_six_groups()
    assert six.period(-10.0) == pytest.approx(-1 / 0.0124, rel=2e-2)  # ~ -80 s


def test_prompt_supercritical():
    pk = PointKinetics.one_group(BETA, LAM, 2e-5)
    assert pk.asymptotic_rate(0.007) == pytest.approx(26.0, rel=1e-3)
    assert asymptotic_rate_approx(0.007, BETA, LAM, 2e-5) == pytest.approx(25.0)
    assert prompt_period(0.001, 2e-5) == pytest.approx(0.02)
    with pytest.raises(ValueError):
        prompt_jump(0.007, BETA)


def test_critical_reactor_stays_constant():
    for pk in (PointKinetics.one_group(), PointKinetics.u235_six_groups()):
        t = np.linspace(0, 100, 11)
        assert np.allclose(pk.step_response(0.0, t, n0=5.0), 5.0)
        assert np.allclose(pk.simulate(t, 0.0, n0=5.0), 5.0)


def test_simulate_matches_step_response():
    pk = PointKinetics.u235_six_groups(generation_time=2e-5)
    t = np.linspace(0, 60, 61)
    exact = pk.step_response(0.002, t)
    stepped = pk.simulate(t, lambda _t: 0.002)
    assert np.allclose(stepped, exact, rtol=1e-8)


def test_six_groups_inhour_roots():
    pk = PointKinetics.u235_six_groups(generation_time=1e-4)
    rho = 0.001
    w = pk.roots(rho)
    assert w.size == 7
    # each root satisfies the inhour equation rho = w Lambda + sum beta_i w / (w + lambda_i)
    for omega in w:
        rhs = omega * pk.generation_time + sum(b * omega / (omega + l) for b, l in zip(pk.beta, pk.decay))
        assert rhs == pytest.approx(rho, rel=1e-6, abs=1e-9)
    assert pk.beta_total == pytest.approx(BETA)


def test_invalid_model():
    with pytest.raises(ValueError):
        PointKinetics((0.001, 0.002), (0.1,), 1e-5)
    with pytest.raises(ValueError):
        PointKinetics.one_group(generation_time=0)
