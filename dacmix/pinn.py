"""Neural correction of the adsorption potential of a base model.

The potential is Psi = Psi_base + sum_{i<j} s_i s_j G_ij(1/T, u) with s = psi/(1 + psi) and
u = ln(1 + psi). The loadings follow from q_i = dPsi/dln p_i.
"""

from itertools import combinations

import numpy as np

from .isotherms import R_KJ

PAIRS = tuple(combinations(range(5), 2))


class Correction:
    def __init__(self, path, isotherms):
        with np.load(path) as f:
            self.members = [
                {k: f[f"{k}_{m}"] for k in ("W1", "b1", "W2", "b2", "W3", "b3", "mean", "std", "gases", "pairs")}
                for m in range(int(f["members"]))
            ]
        self.isotherms = isotherms

    def _pure(self, T, p):
        psi, q = np.zeros(5), np.zeros(5)
        for i in np.flatnonzero(p > 0):
            iso = self.isotherms[i]
            qs, n = np.array(iso["qs"]), np.array(iso["n"])
            u = n * (np.log(iso["b0"]) + np.array(iso["E"]) / (R_KJ * T) + np.log(p[i]))
            psi[i] = np.sum(qs / n * np.logaddexp(0.0, u))
            q[i] = np.sum(qs / (1 + np.exp(-u)))
        return psi, q

    def __call__(self, T, p):
        """Mean loading correction (mol/kg) of the ensemble."""
        psi, q = self._pure(T, p)
        s, u = psi / (1 + psi), np.log1p(psi)
        ds, du = q / (1 + psi) ** 2, q / (1 + psi)
        total = np.zeros(5)
        for m in self.members:
            z = (np.r_[1000.0 / T, u * m["gases"]] - m["mean"]) / m["std"]
            h1 = np.tanh(z @ m["W1"] + m["b1"])
            h2 = np.tanh(h1 @ m["W2"] + m["b2"])
            G = (h2 @ m["W3"] + m["b3"]) * m["pairs"]
            J = (m["W3"].T * (1 - h2**2)) @ (m["W2"].T * (1 - h1**2)) @ m["W1"].T
            dG = J[:, 1:] * m["pairs"][:, None] * m["gases"] / m["std"][1:]
            dPsi_ds, dPsi_du = np.zeros(5), np.zeros(5)
            for k, (i, j) in enumerate(PAIRS):
                dPsi_ds[i] += s[j] * G[k]
                dPsi_ds[j] += s[i] * G[k]
                dPsi_du += s[i] * s[j] * dG[k]
            total += (dPsi_ds * ds + dPsi_du * du) * (p > 0)
        return total / len(self.members)
