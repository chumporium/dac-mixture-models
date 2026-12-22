"""Pure-component isotherms and ideal adsorbed solution theory."""

from math import exp, inf, log, log1p

import numpy as np
from scipy.optimize import brentq

R_KJ = 8.314462618e-3


def _softplus(u):
    return u + log1p(exp(-u)) if u > 0 else log1p(exp(u))


def _saturation(u):
    return 1 / (1 + exp(-u)) if u > -700 else 0.0


class Isotherm:
    """Sum of Langmuir or Sips sites with Arrhenius affinities at temperature T (K)."""

    def __init__(self, qs, b0, E, n, T):
        self.sites = [(q, log(b) + e / (R_KJ * T), k) for q, b, e, k in zip(qs, b0, E, n)]

    def _loading(self, x):
        return sum(q * _saturation(n * (b + x)) for q, b, n in self.sites)

    def _psi(self, x):
        return sum(q / n * _softplus(n * (b + x)) for q, b, n in self.sites)

    def loading(self, p):
        return self._loading(log(max(p, 1e-300)))

    def psi(self, p):
        """Reduced spreading pressure (mol/kg)."""
        return self._psi(log(max(p, 1e-300)))

    def pressure(self, psi):
        """Pressure at which the pure gas has the reduced spreading pressure psi."""
        x = 60.0
        if not self._psi(x) >= psi:
            return inf
        for _ in range(200):
            q = self._loading(x)
            if q == 0.0:
                break
            step = (self._psi(x) - psi) / q
            x -= step
            if abs(step) < 1e-13:
                break
        return exp(x)


def iast(isotherms, p):
    """Return loadings (mol/kg), adsorbed mole fractions and reduced spreading pressure."""
    p = np.asarray(p, float)
    on = np.flatnonzero(p > 0)
    q, x = np.zeros(len(p)), np.zeros(len(p))
    if on.size == 0:
        return q, x, 0.0

    def residual(lnpsi):
        psi = np.exp(lnpsi)
        return sum(p[i] / isotherms[i].pressure(psi) for i in on) - 1.0

    low = max(isotherms[i].psi(p[i]) for i in on)
    high = sum(isotherms[i].psi(p[on].sum()) for i in on) + 1e-300
    a, b = np.log(low) - 1e-9, np.log(high) + 1e-9
    psi = float(np.exp(brentq(residual, a, b, xtol=1e-13, rtol=1e-13))) if residual(a) > 0 else low

    p0 = np.array([isotherms[i].pressure(psi) for i in on])
    xa = p[on] / p0
    xa /= xa.sum()
    total = 1.0 / sum(xi / isotherms[i].loading(pi) for i, xi, pi in zip(on, xa, p0) if xi > 0)
    x[on], q[on] = xa, xa * total
    return q, x, psi
