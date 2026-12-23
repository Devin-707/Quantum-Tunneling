"""Analytic results for a 1D rectangular barrier (natural units: hbar = m = 1)."""
from __future__ import annotations

import numpy as np


def transmission_rect(E, V0: float, a: float):
    """Exact transmission probability T(E) through a rectangular barrier.

    Barrier height ``V0`` and width ``a``. Works for E < V0 (tunneling),
    E > V0 (over-the-barrier, with resonances) and E == V0.
    """
    E = np.asarray(E, dtype=float)
    d = E - V0
    k2 = np.sqrt(2.0 * d + 0j)  # imaginary when E < V0 -> sin^2 becomes -sinh^2
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = np.sin(k2 * a) ** 2
        T = (1.0 / (1.0 + V0**2 * s2 / (4.0 * E * d))).real
    T_at_threshold = 1.0 / (1.0 + V0 * a**2 / 2.0)
    return np.where(np.isclose(d, 0.0), T_at_threshold, T)


def decay_constant(E: float, V0: float) -> float:
    """kappa = sqrt(2m(V0-E))/hbar: inside the barrier psi ~ exp(-kappa x)."""
    if E >= V0:
        return 0.0
    return float(np.sqrt(2.0 * (V0 - E)))
