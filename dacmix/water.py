"""Saturation pressure of water: TIP4P models and real water (Pa)."""

import numpy as np

T_TIP4P = np.array([300, 325, 350, 375, 400, 425, 450, 475, 500, 525.0])
P_TIP4P = np.array([5.137e-2, 1.960e-1, 6.004e-1, 1.550, 3.503, 7.112, 13.27, 23.16, 38.15, 60.41]) * 1e5
T_EW = np.array([300, 325, 350, 375, 400, 425, 450.0])
P_EW = np.array([0.012, 0.054, 0.189, 0.558, 1.342, 2.925, 5.839]) * 1e5

WATER_MODEL = {
    "CALF-20": "TIP4P-Ew",
    "KAUST-7": "TIP4P",
    "KEN-KENVOR": "TIP4P",
    "MOF-303": "TIP4P",
    "Mg-MOF-74": "TIP4P-Ew",
    "SIFSIX-3-Ni": "TIP4P",
    "UiO-66": "TIP4P",
}


def _fits(T, P, upper):
    out = []
    for t in upper:
        m = T <= t
        for terms in (3, 2):
            if terms == 3 and m.sum() < 4:
                continue
            X = np.c_[np.ones(m.sum()), 1 / T[m], np.log(T[m])][:, :terms]
            out.append(np.linalg.lstsq(X, np.log(P[m]), rcond=None)[0])
    return out


FITS = {
    "TIP4P": _fits(T_TIP4P, P_TIP4P, (350, 400, 450, 525)),
    "TIP4P-Ew": _fits(T_EW, P_EW, (350, 400, 450)),
}


def saturation(model, T):
    """Median of Clausius-Clapeyron type fits to the simulated coexistence data."""
    x = np.array([1.0, 1.0 / T, np.log(T)])
    return float(np.median([np.exp(k @ x[: len(k)]) for k in FITS[model]]))


def saturation_liquid(T):
    """Real liquid or supercooled water (Murphy and Koop, 2005)."""
    return float(
        np.exp(
            54.842763 - 6763.22 / T - 4.210 * np.log(T) + 0.000367 * T
            + np.tanh(0.0415 * (T - 218.8)) * (53.878 - 1331.22 / T - 9.44523 * np.log(T) + 0.014025 * T)
        )
    )
