"""Mixture models with the fitted parameters of each material."""

import json
from pathlib import Path

import numpy as np

from . import GASES, SELECTED
from .isotherms import Isotherm, iast
from .pinn import Correction
from .rast import activity_model, rast
from .vacancy import vacancy

DATA = Path(__file__).resolve().parents[1] / "data"
PRESENT = {
    "five gases": (0, 1, 2, 3, 4),
    "O2 and Ar as N2": (0, 1, 2),
    "no inert gases": (0, 1),
    "no H2O": (0, 2, 3, 4),
}


def _read(path):
    return json.loads((DATA / path).read_text())


def _guard(model):
    """Return None instead of a non-finite or failed result."""

    def loading(T, p):
        p = np.asarray(p, float)
        with np.errstate(all="ignore"):
            try:
                q = model(float(T), p)
            except (ArithmeticError, RuntimeError, ValueError):
                return None
        if q is None or not np.all(np.isfinite(q[p > 0])):
            return None
        return np.where(p > 0, q, 0.0)

    return loading


def available(material):
    """Models with fitted parameters for the material."""
    models = ["IAST", "RAST"]
    if material in ("KAUST-7", "MOF-303"):
        models.append("PINN-IAST")
    if material == "Mg-MOF-74":
        models += ["VST", "PINN-VST"]
    return models


def _isotherms(material):
    fits = _read(f"isotherms/{material}.json")
    return [fits[g] for g in GASES]


def _at(fits, T):
    return [Isotherm(f["qs"], f["b0"], f["E"], f["n"], T) for f in fits]


def load_rast(material, form, parameters):
    """Return q(T, p) of RAST with the given parameters."""
    fits = _isotherms(material)
    return _guard(lambda T, p: rast(_at(fits, T), p, *activity_model(form, parameters, T)))


def load_model(material, name="selected"):
    """Return q(T, p): loadings in mol/kg for T in K and partial pressures in Pa, ordered as GASES."""
    name = SELECTED[material] if name == "selected" else name
    if name not in available(material):
        raise ValueError(f"no parameters of {name} for {material}")
    fits = _isotherms(material)
    ideal = _guard(lambda T, p: iast(_at(fits, T), p)[0])
    if name == "IAST":
        return ideal

    if name == "RAST":
        par = _read(f"parameters/{material}_rast.json")
        return load_rast(material, par["form"], par["parameters"])

    base = ideal
    if name in ("VST", "PINN-VST"):
        par = _read(f"parameters/{material}_vst.json")
        solution = _guard(lambda T, p: vacancy(par["pure"], par["pair"], T, p))
        if name == "VST":
            return solution

        def base(T, p):
            q = solution(T, p)
            q = np.full(5, np.nan) if q is None else q
            bad = (p > 0) & ~(q > 0)
            if not bad.any():
                return q
            q_ideal = ideal(T, p)
            return None if q_ideal is None else np.where(bad, q_ideal, q)

    correction = Correction(DATA / f"parameters/{material}_pinn.npz", fits)

    def corrected(T, p):
        q = base(T, p)
        return None if q is None else q + correction(T, p)

    return _guard(corrected)


def simplify(model, description):
    """Omit gases from the adsorbed phase. Omitted gases stay in the gas phase."""
    if description == "five gases":
        return model
    present = list(PRESENT[description])
    lumped = description == "O2 and Ar as N2"

    def loading(T, p):
        p = np.asarray(p, float)
        kept = np.zeros(5)
        kept[present] = p[present]
        if lumped:
            kept[2] = p[2] + p[3] + p[4]
        if not kept.any():
            return np.zeros(5)
        q = model(T, kept)
        if q is not None and lumped and kept[2] > 0:
            q = q.copy()
            q[2:] = q[2] * p[2:] / kept[2]
        return q

    return loading
