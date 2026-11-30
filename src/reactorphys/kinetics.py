"""Point kinetics with any number of delayed neutron groups.

Equations, with n the neutron population and C_i the precursor concentrations::

    dn/dt   = (rho - beta) / Lambda * n + sum_i lambda_i * C_i
    dC_i/dt = beta_i / Lambda * n - lambda_i * C_i

For a constant reactivity the system is linear (dx/dt = A x) and is solved
exactly with the eigen-decomposition of A. The eigenvalues of A are the roots
omega of the inhour equation; the largest one is the asymptotic growth rate
and 1/omega is the stable reactor period.

Quick one-group formulas (valid for rho < beta) are also provided:
prompt jump ``beta / (beta - rho)`` and ``omega ~ lambda * rho / (beta - rho)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# Keepin's six-group data for thermal fission of U235
_U235_ABUNDANCES = (0.033, 0.219, 0.196, 0.395, 0.115, 0.042)
_U235_DECAY = (0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01)  # 1/s
U235_BETA = 0.0065


@dataclass(frozen=True)
class PointKinetics:
    """Point kinetics model.

    Parameters
    ----------
    beta : sequence of float
        Delayed neutron fraction of each group (their sum is beta).
    decay : sequence of float
        Precursor decay constant of each group (1/s).
    generation_time : float
        Prompt neutron generation time Lambda (s).
    """

    beta: tuple[float, ...]
    decay: tuple[float, ...]
    generation_time: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "beta", tuple(float(b) for b in np.atleast_1d(self.beta)))
        object.__setattr__(self, "decay", tuple(float(d) for d in np.atleast_1d(self.decay)))
        if len(self.beta) != len(self.decay):
            raise ValueError("beta and decay must have the same number of groups")
        if any(b < 0 for b in self.beta) or any(d <= 0 for d in self.decay):
            raise ValueError("beta must be >= 0 and decay constants > 0")
        if self.generation_time <= 0:
            raise ValueError("generation_time must be positive")

    # ----- constructors -------------------------------------------------
    @classmethod
    def one_group(cls, beta: float = U235_BETA, decay: float = 0.08, generation_time: float = 1e-5) -> "PointKinetics":
        """Single delayed group model (the usual exercise model)."""
        return cls((beta,), (decay,), generation_time)

    @classmethod
    def u235_six_groups(cls, generation_time: float = 1e-5, beta: float = U235_BETA) -> "PointKinetics":
        """Six delayed groups for thermal fission of U235 (Keepin)."""
        return cls(tuple(a * beta for a in _U235_ABUNDANCES), _U235_DECAY, generation_time)

    # ----- properties ---------------------------------------------------
    @property
    def beta_total(self) -> float:
        """Total delayed neutron fraction."""
        return sum(self.beta)

    @property
    def groups(self) -> int:
        """Number of delayed neutron groups."""
        return len(self.beta)

    # ----- linear system ------------------------------------------------
    def matrix(self, rho: float) -> np.ndarray:
        """Matrix A of dx/dt = A x, with x = (n, C_1, ..., C_G)."""
        g = self.groups
        lam = np.array(self.decay)
        A = np.zeros((g + 1, g + 1))
        A[0, 0] = (rho - self.beta_total) / self.generation_time
        A[0, 1:] = lam
        A[1:, 0] = np.array(self.beta) / self.generation_time
        A[1:, 1:] = -np.diag(lam)
        return A

    def equilibrium_state(self, n0: float = 1.0) -> np.ndarray:
        """State vector of a critical reactor at population n0 (C_i = beta_i n0 / (Lambda lambda_i))."""
        c = np.array(self.beta) * n0 / (self.generation_time * np.array(self.decay))
        return np.concatenate(([n0], c))

    def roots(self, rho: float) -> np.ndarray:
        """Roots of the inhour equation (eigenvalues of A), sorted in decreasing order."""
        w = np.linalg.eigvals(self.matrix(rho))
        return np.sort(w.real)[::-1]

    def asymptotic_rate(self, rho: float) -> float:
        """Asymptotic growth rate omega (1/s): the largest inhour root."""
        return float(self.roots(rho)[0])

    def period(self, rho: float) -> float:
        """Stable reactor period T = 1/omega (s). Infinite at criticality."""
        w = self.asymptotic_rate(rho)
        return float("inf") if abs(w) < 1e-12 else 1.0 / w

    def doubling_time(self, rho: float) -> float:
        """Time to double the population once the transient is over (s), for rho > 0."""
        w = self.asymptotic_rate(rho)
        if w <= 0:
            raise ValueError("the population does not grow for this reactivity")
        return np.log(2) / w

    # ----- time evolution -----------------------------------------------
    def step_response(self, rho: float, times: Sequence[float], n0: float = 1.0, t0: float = 0.0) -> np.ndarray:
        """Population n(t) after a reactivity step rho inserted at t0 in a critical reactor.

        Before t0 the population stays at n0. The solution is exact for the
        point kinetics model (including the prompt jump).
        """
        t = np.asarray(times, dtype=float)
        x0 = self.equilibrium_state(n0)
        w, V = np.linalg.eig(self.matrix(rho))
        coeffs = np.linalg.solve(V, x0)
        dt = np.clip(t - t0, 0.0, None)
        # n(t) = sum_k V[0,k] * coeffs[k] * exp(w_k * dt)
        n = (V[0, :] * coeffs) @ np.exp(np.outer(w, dt))
        return n.real

    def simulate(
        self,
        times: Sequence[float],
        rho: Callable[[float], float] | float,
        n0: float = 1.0,
    ) -> np.ndarray:
        """Population on a time grid for a time-dependent reactivity rho(t).

        The reactivity is taken constant on each interval (value at the middle
        of the interval) and each step is integrated exactly. Use a fine grid
        for fast reactivity changes. The reactor starts critical at n0.
        """
        t = np.asarray(times, dtype=float)
        if t.ndim != 1 or t.size < 1 or np.any(np.diff(t) < 0):
            raise ValueError("times must be a non-empty increasing 1D sequence")
        rho_f = rho if callable(rho) else (lambda _t, r=float(rho): r)
        x = self.equilibrium_state(n0)
        out = np.empty_like(t)
        out[0] = x[0]
        for k in range(1, t.size):
            dt = t[k] - t[k - 1]
            A = self.matrix(rho_f(0.5 * (t[k] + t[k - 1])))
            w, V = np.linalg.eig(A)
            x = (V @ (np.exp(w * dt) * np.linalg.solve(V, x))).real
            out[k] = x[0]
        return out


# ----- one-group quick formulas -------------------------------------------
def prompt_jump(rho: float, beta: float) -> float:
    """Prompt jump (or drop) ratio n+/n0 = beta / (beta - rho), valid for rho < beta."""
    if rho >= beta:
        raise ValueError("prompt jump approximation requires rho < beta (prompt critical otherwise)")
    return beta / (beta - rho)


def asymptotic_rate_approx(rho: float, beta: float, decay: float, generation_time: float | None = None) -> float:
    """Approximate asymptotic rate omega (1/s).

    * ``rho < beta``: ``omega ~ lambda * rho / (beta - rho)``
    * ``rho > beta`` (prompt supercritical, needs ``generation_time``):
      ``omega ~ (rho - beta) / Lambda``
    """
    if rho < beta:
        return decay * rho / (beta - rho)
    if generation_time is None:
        raise ValueError("prompt supercritical case needs generation_time")
    return (rho - beta) / generation_time


def prompt_period(rho: float, generation_time: float) -> float:
    """Period without delayed neutrons: T = Lambda / rho (s)."""
    if rho == 0:
        return float("inf")
    return generation_time / rho
