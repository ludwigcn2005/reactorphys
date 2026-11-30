"""Four-factor formula, leakage and reactivity.

Notation:

* ``k_inf = eps * p * f * eta``      (infinite medium)
* ``k_eff = k_inf * P_NL``           (P_NL: non-leakage probability)
* ``rho   = (k_eff - 1) / k_eff``    (reactivity)
"""

from __future__ import annotations

from typing import Sequence

from .constants import PCM


def eta(nu: float, sigma_f: float, sigma_a: float) -> float:
    """Reproduction factor: neutrons emitted per neutron absorbed in the fuel.

    Works with microscopic (barns) or macroscopic (1/cm) cross sections, as
    long as both use the same unit: ``eta = nu * sigma_f / sigma_a``.
    """
    if sigma_a <= 0:
        raise ValueError("sigma_a must be positive")
    if not 0 <= sigma_f <= sigma_a:
        raise ValueError("sigma_f must be between 0 and sigma_a")
    return nu * sigma_f / sigma_a


def thermal_utilization(
    sigma_a_fuel: float,
    sigma_a_others: Sequence[float] | float,
    volume_fuel: float = 1.0,
    volumes_others: Sequence[float] | float = 1.0,
) -> float:
    """Thermal utilization factor f: share of thermal absorptions in the fuel.

    ``f = V_fuel*Sigma_a,fuel / (V_fuel*Sigma_a,fuel + sum_i V_i*Sigma_a,i)``

    With the default volumes of 1, the arguments are simply absorption rates
    (or macroscopic cross sections of a homogeneous mixture).
    """
    others = [sigma_a_others] if isinstance(sigma_a_others, (int, float)) else list(sigma_a_others)
    vols = [volumes_others] * len(others) if isinstance(volumes_others, (int, float)) else list(volumes_others)
    if len(vols) != len(others):
        raise ValueError("volumes_others must have the same length as sigma_a_others")
    fuel = volume_fuel * sigma_a_fuel
    total = fuel + sum(v * s for v, s in zip(vols, others))
    if total <= 0:
        raise ValueError("total absorption must be positive")
    return fuel / total


def k_infinity(eps: float = 1.0, p: float = 1.0, f: float = 1.0, eta: float = 1.0) -> float:
    """Four-factor formula ``k_inf = eps * p * f * eta``.

    eps : fast fission factor (1 if all fissions are thermal)
    p   : resonance escape probability (1 without fertile nuclides)
    f   : thermal utilization (1 if only the fuel absorbs)
    eta : reproduction factor
    """
    for name, value in (("eps", eps), ("p", p), ("f", f), ("eta", eta)):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    if p > 1 or f > 1:
        raise ValueError("p and f are probabilities and cannot exceed 1")
    return eps * p * f * eta


def k_effective(k_inf: float, non_leakage: float) -> float:
    """``k_eff = k_inf * P_NL``."""
    _check_probability(non_leakage)
    return k_inf * non_leakage


def non_leakage_probability(k_eff: float, k_inf: float) -> float:
    """Non-leakage probability deduced from both multiplication factors."""
    if k_inf <= 0:
        raise ValueError("k_inf must be positive")
    p = k_eff / k_inf
    _check_probability(p)
    return p


def critical_leakage_limit(k_inf: float) -> float:
    """Largest leakage fraction (1 - P_NL) compatible with criticality (k_eff = 1)."""
    if k_inf < 1:
        raise ValueError("a medium with k_inf < 1 cannot be critical")
    return 1.0 - 1.0 / k_inf


def reactivity(k_eff: float) -> float:
    """Reactivity ``rho = (k - 1) / k`` (dimensionless)."""
    if k_eff <= 0:
        raise ValueError("k_eff must be positive")
    return (k_eff - 1.0) / k_eff


def k_from_reactivity(rho: float) -> float:
    """Inverse of :func:`reactivity`: ``k = 1 / (1 - rho)``."""
    if rho >= 1:
        raise ValueError("rho must be lower than 1")
    return 1.0 / (1.0 - rho)


def to_pcm(rho: float) -> float:
    """Convert a dimensionless reactivity to pcm."""
    return rho / PCM


def from_pcm(rho_pcm: float) -> float:
    """Convert a reactivity in pcm to a dimensionless value."""
    return rho_pcm * PCM


def to_dollars(rho: float, beta: float) -> float:
    """Reactivity in dollars (rho / beta); 1 $ is prompt criticality."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    return rho / beta


def state(rho: float, beta: float | None = None) -> str:
    """Describe the reactor state: subcritical, critical, (delayed/prompt) supercritical."""
    if abs(rho) < 1e-12:
        return "critical"
    if rho < 0:
        return "subcritical"
    if beta is None:
        return "supercritical"
    return "prompt supercritical" if rho >= beta else "delayed supercritical"


def _check_probability(p: float) -> None:
    if not 0 <= p <= 1:
        raise ValueError(f"a probability must be between 0 and 1, got {p:.4g}")
