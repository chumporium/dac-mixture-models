"""Real adsorbed solution theory with a spreading-pressure correction of the excess Gibbs energy."""

import numpy as np
from scipy.optimize import root

from .isotherms import iast

T_REF = 298.0
PAIRS = ((0, 1), (2, 1), (3, 1), (4, 1), (2, 0), (3, 0), (4, 0), (2, 3), (2, 4), (3, 4))


class Margules:
    def __init__(self, A):
        self.A = A

    def excess(self, x):
        return 0.5 * float(x @ self.A @ x)

    def lngamma(self, x):
        return self.A @ x - self.excess(x)


class Wilson:
    def __init__(self, L):
        self.L = L

    def excess(self, x):
        return -float(x @ np.log(self.L @ x))

    def lngamma(self, x):
        s = self.L @ x
        return 1.0 - np.log(s) - self.L.T @ (x / s)


def activity_model(form, params, T):
    """Return the activity model at T and the constant C of the spreading-pressure factor."""
    t = 1000.0 / T - 1000.0 / T_REF
    params = np.asarray(params, float)
    if form == "margules":
        A = np.zeros((5, 5))
        for (i, j), (a, b) in zip(PAIRS, params[:-1].reshape(-1, 2)):
            A[i, j] = A[j, i] = a + b * t
        model = Margules(A)
    else:
        L = np.ones((5, 5))
        for (i, j), (a, b, c, d) in zip(PAIRS, params[:-1].reshape(-1, 4)):
            L[i, j], L[j, i] = np.exp(a + b * t), np.exp(c + d * t)
        model = Wilson(L)
    return model, float(np.exp(params[-1]))


def rast(isotherms, p, model, C):
    """Return loadings (mol/kg), or None if the equations are not solved."""
    p = np.asarray(p, float)
    on = np.flatnonzero(p > 0)
    _, x0, psi0 = iast(isotherms, p)

    def full(xa):
        x = np.zeros(len(p))
        x[on] = xa
        return x

    def residual(z):
        psi, xa = np.exp(z[0]), np.exp(z[1:])
        x = full(xa)
        lng = -np.expm1(-C * psi) * model.lngamma(x / x.sum())
        r = [np.log(p[i]) - z[1 + k] - lng[i] - np.log(isotherms[i].pressure(psi)) for k, i in enumerate(on)]
        return np.r_[r, xa.sum() - 1.0]

    z0 = np.r_[np.log(psi0), np.log(np.maximum(x0[on], 1e-300))]
    s = root(residual, z0, method="hybr", tol=1e-12)
    if not s.success or np.max(np.abs(s.fun)) > 1e-8:
        s = root(residual, z0, method="lm", tol=1e-13)
    if not np.max(np.abs(s.fun)) < 1e-8:
        return None

    psi, x = float(np.exp(s.x[0])), full(np.exp(s.x[1:]))
    x /= x.sum()
    inverse = sum(x[i] / isotherms[i].loading(isotherms[i].pressure(psi)) for i in on)
    return x / (inverse + model.excess(x) * C * np.exp(-C * psi))
