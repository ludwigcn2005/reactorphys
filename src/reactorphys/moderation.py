"""Neutron slowing down by elastic scattering (moderation)."""

from __future__ import annotations

import math


def alpha(A: float) -> float:
    """Collision parameter ((A - 1) / (A + 1))^2: minimal energy ratio E'/E after one collision."""
    if A < 1:
        raise ValueError("mass number A must be >= 1")
    return ((A - 1) / (A + 1)) ** 2


def xi(A: float) -> float:
    """Average lethargy gain per collision, xi = 1 + alpha ln(alpha) / (1 - alpha).

    Exactly 1 for hydrogen (A = 1). The approximation 2 / (A + 2/3) is close
    for A > 10.
    """
    a = alpha(A)
    if a == 0:
        return 1.0
    return 1.0 + a * math.log(a) / (1.0 - a)


def xi_mixture(components: list[tuple[float, float]]) -> float:
    """Average xi of a mixture weighted by scattering: sum(xi_i Ss_i) / sum(Ss_i).

    ``components`` is a list of ``(A, Sigma_s)`` pairs.
    """
    total = sum(s for _, s in components)
    if total <= 0:
        raise ValueError("total scattering cross section must be positive")
    return sum(xi(A) * s for A, s in components) / total


def collisions_to_slow_down(E0: float, E: float, A: float | None = None, xi_value: float | None = None) -> float:
    """Average number of collisions to slow down from E0 to E: ln(E0 / E) / xi.

    Energies can be in any (same) unit. Give either the mass number ``A`` or
    directly ``xi_value`` (for a mixture).
    """
    if E0 <= 0 or E <= 0 or E >= E0:
        raise ValueError("energies must satisfy 0 < E < E0")
    if xi_value is None:
        if A is None:
            raise ValueError("give A or xi_value")
        xi_value = xi(A)
    return math.log(E0 / E) / xi_value


def moderating_power(xi_value: float, sigma_s: float) -> float:
    """Slowing-down power xi * Sigma_s (1/cm)."""
    return xi_value * sigma_s


def moderating_ratio(xi_value: float, sigma_s: float, sigma_a: float) -> float:
    """Moderating ratio xi * Sigma_s / Sigma_a (higher is better)."""
    if sigma_a <= 0:
        raise ValueError("sigma_a must be positive")
    return xi_value * sigma_s / sigma_a
