"""Equilibrium temperature-vacuum swing adsorption cycle for five gases and humid air.

Adsorption at 1 atm, evacuation, intermediate heating and product heating are solved as a sequence
of open-end desorption steps per kilogram of adsorbent.
"""

import json
from itertools import product

import numpy as np
from scipy.optimize import least_squares, root

from . import GASES
from .models import DATA, load_model, simplify
from .water import WATER_MODEL, saturation

R = 8.314462618
P_ATM = 101325.0
Y_CO2 = 420e-6
DRY_AIR = np.array([0.7808, 0.2095, 0.0093]) / (0.7808 + 0.2095 + 0.0093)
M_CO2 = 0.04401
STEPS_EVACUATION, STEPS_INTERMEDIATE, STEPS_PRODUCT = 24, 6, 8
VOID_BED, VOID_PELLET = 0.37, 0.35
HEAT_CAPACITY = 1.0
PUMP_EFFICIENCY, T_PUMP = 0.5, 300.0
RESIDUAL_LIMIT = 5e-2

T_ADS = (243.0, 273.0, 288.0, 298.0)
RH = (0.0, 0.2, 0.5, 0.8)
T_DES = (333.0, 353.0, 373.0, 393.0)
P_VAC = (1e3, 3e3, 1e4)
DT_INTERMEDIATE = (0.0, 10.0, 25.0, 45.0)


def feed(material, T, rh):
    """Partial pressures (Pa) of humid air; rh refers to the water model of the material."""
    pw = rh * saturation(WATER_MODEL[material], T)
    pc = Y_CO2 * P_ATM
    return np.array([pc, pw, *((P_ATM - pw - pc) * DRY_AIR)])


def void_volume(density):
    """Void volume of bed and pellets (m3/kg) for a crystal density in kg/m3."""
    return (VOID_BED + (1 - VOID_BED) * VOID_PELLET) / (density * (1 - VOID_PELLET) * (1 - VOID_BED))


class Cycle:
    def __init__(self, material, model="selected", description="five gases"):
        self.material = material
        self.loading = simplify(load_model(material, model), description)
        self.volume = void_volume(json.loads((DATA / "materials.json").read_text())[material]["density"])
        fits = json.loads((DATA / f"isotherms/{material}.json").read_text())
        self.heat = np.array([np.average(fits[g]["E"], weights=fits[g]["qs"]) for g in GASES])

    def _q(self, T, p):
        q = self.loading(T, np.maximum(p, 0.0))
        return np.full(5, np.nan) if q is None else q

    def _gas(self, T):
        return self.volume / (R * T)

    @staticmethod
    def _present(N):
        return N > max(1e-14, 1e-10 * N.sum())

    @staticmethod
    def _solve(F, guesses):
        best, error = None, np.inf
        for x0 in guesses:
            for method, options in (("hybr", {"maxfev": 400}), ("lm", {"maxiter": 400})):
                try:
                    s = root(F, x0, method=method, tol=1e-10, options=options)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                e = float(np.max(np.abs(s.fun)))
                if np.isfinite(e) and e < error:
                    best, error = s.x, e
                if error < 1e-7:
                    return best, error
        if best is not None and error > 1e-4:
            try:
                s = least_squares(F, np.clip(best, -70.0, 15.0), bounds=(-80.0, 20.0), xtol=1e-12, ftol=1e-12, max_nfev=300)
            except (ValueError, np.linalg.LinAlgError):
                return best, error
            e = float(np.max(np.abs(s.fun)))
            if e < error:
                best, error = s.x, e
        return best, error

    def _equilibrium(self, T, N, p0):
        """Partial pressures of a closed bed with the content N."""
        on = self._present(N)
        c = self._gas(T)
        scale = N[on] + 1e-6 * N.sum()

        def F(u):
            p = np.zeros(5)
            p[on] = np.exp(np.clip(u, -80.0, 20.0))
            return (self._q(T, p) + c * p - N)[on] / scale

        guesses = (np.log(np.maximum(p0[on], 1e-12)), np.log(np.maximum(N[on] / (c + 1e-30) * 1e-3, 1e-12)))
        x, error = self._solve(F, guesses)
        p = np.zeros(5)
        if x is not None:
            p[on] = np.exp(np.clip(x, -80.0, 20.0))
        return p, error

    def desorb(self, T, N, P, p0):
        """Release gas until the bed is in equilibrium at T and total pressure P."""
        p, error = self._equilibrium(T, N, p0)
        if p.sum() <= P:
            return np.zeros(5), p, error
        on = self._present(N)
        k = int(on.sum())
        c = self._gas(T)
        scale = N[on] + 1e-6 * N.sum()

        def unpack(z):
            z = np.clip(z, -80.0, 20.0)
            y = np.zeros(5)
            y[on] = np.exp(z[:k])
            return y, float(np.exp(z[k]))

        def F(z):
            y, n = unpack(z)
            return np.r_[(self._q(T, y * P) + (c * P + n) * y - N)[on] / scale, y.sum() - 1.0]

        guesses = (
            np.r_[np.log(np.maximum(p[on] / p.sum(), 1e-30)), np.log(max(c * (p.sum() - P), 1e-9))],
            np.r_[np.log(np.maximum(N[on] / N[on].sum(), 1e-30)), np.log(max(0.1 * N.sum(), 1e-9))],
        )
        x, error = self._solve(F, guesses)
        if x is None:
            return np.zeros(5), p, 1.0
        y, n = unpack(x)
        y /= y.sum()
        return np.minimum(n * y, N), y * P, error

    def run(self, T_ads, rh, T_des, P_vac, dT_intermediate):
        """Return the performance of one cycle; amounts in mol/kg, heat and work in kJ/kg."""
        p = feed(self.material, T_ads, rh)
        q_feed = self._q(T_ads, p)
        N = q_feed + self._gas(T_ads) * p
        T_mid = min(T_ads + dT_intermediate, T_des)

        path = [(T_ads, P, "evacuation") for P in np.geomspace(P_ATM, P_vac, STEPS_EVACUATION + 1)[1:]]
        for start, end, count, stage in (
            (T_ads, T_mid, STEPS_INTERMEDIATE, "intermediate"),
            (T_mid, T_des, STEPS_PRODUCT, "product"),
        ):
            if end > start + 1e-9:
                path += [(start + f * (end - start), P_vac, stage) for f in np.linspace(0, 1, count + 1)[1:]]

        released = {"evacuation": np.zeros(5), "intermediate": np.zeros(5), "product": np.zeros(5)}
        work, residual = 0.0, 0.0
        for T, P, stage in path:
            r, p, error = self.desorb(T, N, P, p)
            residual = max(residual, error)
            N = np.maximum(N - r, 0.0)
            work += r.sum() * R * T_PUMP * np.log(P_ATM / P) / PUMP_EFFICIENCY / 1e3
            released[stage] += r

        out = released["product"]
        vent = released["evacuation"] + released["intermediate"]
        heat = HEAT_CAPACITY * (T_des - T_ads) + float(self.heat @ (released["intermediate"] + out))
        dry = out.sum() - out[1]
        mass = out[0] * M_CO2
        return {
            "T_ads": T_ads, "RH": rh, "T_des": T_des, "P_vac": P_vac, "dT_intermediate": dT_intermediate,
            "feed_CO2": q_feed[0], "feed_H2O": q_feed[1],
            **{f"product_{g}": v for g, v in zip(GASES, out)},
            "vent_CO2": vent[0],
            "dry_purity": out[0] / dry if dry > 1e-12 else np.nan,
            "heat": heat, "work": work,
            "energy_MJ_per_kg": (heat + work) / mass / 1e3 if mass > 1e-9 else np.inf,
            "residual": residual, "solved": residual < RESIDUAL_LIMIT,
        }


def conditions():
    """The 768 cycle conditions."""
    return list(product(T_ADS, RH, T_DES, P_VAC, DT_INTERMEDIATE))
