"""Vacancy solution theory with Wilson activity coefficients."""

from itertools import combinations

import numpy as np
from scipy.optimize import least_squares, root

from .isotherms import R_KJ

PAIRS = tuple(combinations(range(5), 2))


def pure_parameters(P, T):
    ln_n, r, ln_b, E, ln_m = P
    n_inf = np.exp(ln_n + r / T)
    return n_inf, np.exp(ln_b + E / (R_KJ * T)), np.exp(ln_m) * n_inf - 1


def pure_loading(P, T, p):
    n_inf, b, a = pure_parameters(P, T)

    def residual(s):
        theta = 1 / (1 + np.exp(-s))
        return np.log(n_inf / b) + s + a**2 * theta / (1 + a * theta) - np.log(p)

    lo, hi = -700.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if residual(mid) <= 0 else (lo, mid)
        if hi - lo <= 1e-15 * max(abs(hi), 1e-300):
            break
    return n_inf / (1 + np.exp(-0.5 * (lo + hi)))


def wilson_lngamma(x, alpha):
    L = 1.0 / (alpha + 1)
    s = L @ x
    return 1 - np.log(s) - (L / s[:, None]).T @ x


def _fallback(F, z, tol):
    def G(v):
        r = F(v)
        return np.full(len(v), 1e3) if r is None else r

    for method in ("hybr", "lm"):
        s = root(G, z, method=method, tol=1e-14)
        if np.all(np.isfinite(s.x)) and np.max(np.abs(G(s.x))) < tol:
            return s.x
    s = least_squares(G, z, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=5000)
    return s.x if np.all(np.isfinite(s.x)) and np.max(np.abs(G(s.x))) < tol else None


def _newton(F, z, max_iter=300, tol=1e-11, h=1e-7):
    r = F(z)
    for _ in range(max_iter):
        if r is None:
            return None
        if np.max(np.abs(r)) < tol:
            return z
        J = np.empty((len(z), len(z)))
        for j in range(len(z)):
            step = h
            shifted = z.copy()
            shifted[j] += step
            rj = F(shifted)
            if rj is None:
                step = -h
                shifted[j] -= 2 * h
                rj = F(shifted)
                if rj is None:
                    return None
            J[:, j] = (rj - r) / step
        try:
            dz = np.clip(-np.linalg.solve(J, r), -40, 40)
        except np.linalg.LinAlgError:
            return None
        t = 1.0
        while t > 1e-7:
            zn = z + t * dz
            rn = F(zn)
            if rn is not None and np.linalg.norm(rn) < np.linalg.norm(r) * (1 - 1e-4 * t):
                break
            t /= 2
        else:
            return _fallback(F, z, tol)
        z, r = zn, rn
    return z if r is not None and np.max(np.abs(r)) < tol else _fallback(F, z, tol)


def vacancy(pure, pair, T, p):
    """Return loadings (mol/kg), or None if the equations are not solved."""
    p = np.asarray(p, float)
    on = np.flatnonzero(p > 0)
    n = len(on)
    d = np.zeros((5, 5))
    for (i, j), v in zip(PAIRS, pair):
        d[i, j], d[j, i] = v, -v
    n_inf, b, a = np.array([pure_parameters(pure[i], T) for i in on]).T
    ratio = np.r_[a + 1, 1.0]
    D = np.zeros((n + 1, n + 1))
    D[:n, :n] = d[np.ix_(on, on)]
    alpha = ratio[:, None] / ratio[None, :] * np.exp(D) - 1
    lnp = np.log(p[on])

    def residual(z):
        nm, x = np.exp(z[0]), np.exp(z[1:])
        nm_inf = x @ n_inf
        xv = 1 - nm / nm_inf
        if xv <= 0:
            return None
        xs = nm * x / nm_inf
        lng = wilson_lngamma(np.r_[xs, xv], alpha)
        lnv = lng[-1] + np.log(xv)
        rhs = lng[:n] + np.log(xs) + np.log(n_inf / b) + a - np.log1p(a) + ((n_inf - nm_inf) / nm - 1) * lnv
        return np.r_[rhs - lnp, x.sum() - 1]

    q0 = np.array([pure_loading(pure[i], T, p[i]) for i in on])
    scale = 0.5 / max((q0 / n_inf).sum(), 0.5)
    z = np.r_[np.log(max(q0.sum() * scale, 1e-300)), np.log(np.maximum(q0 / q0.sum(), 1e-300))]
    z = _newton(residual, z)
    if z is None:
        return None
    q = np.zeros(5)
    q[on] = np.exp(z[0]) * np.exp(z[1:])
    return q
