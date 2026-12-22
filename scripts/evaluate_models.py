"""Compare the predicted loadings with GCMC at the process states."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dacmix import GASES, INERTS, MATERIALS, SELECTED
from dacmix.cycle import R, void_volume

LIMIT = 0.25
WELL_CONVERGED = ("converged", "noise-limited", "small drift")
KEY = ["material", "state", "gas"]
INFO = json.loads((ROOT / "data/materials.json").read_text())
VOLUME = {m: void_volume(INFO[m]["density"]) for m in MATERIALS}
COLUMN = {"PINN-VST": "PINN-base"}


def below_saturation(material, rh):
    """With TIP4P, a nominal RH of 0.8 exceeds the saturation of real water."""
    return rh > 0 and (rh < 0.7 or material in ("CALF-20", "Mg-MOF-74"))


def load():
    states = pd.read_csv(ROOT / "data/gcmc/process_states.csv")
    wide = pd.read_csv(ROOT / "results/model_predictions.csv")
    models = [c for c in wide.columns if c not in KEY]
    wide["selected"] = [row[COLUMN.get(SELECTED[row["material"]], SELECTED[row["material"]])] for _, row in wide.iterrows()]
    return states, wide, models + ["selected"]


def errors(states, wide, models):
    gcmc = states.melt(["material", "state"], [f"q_{g}" for g in GASES], "gas", "gcmc")
    gcmc["gas"] = gcmc.gas.str[2:]
    d = wide.merge(gcmc, on=KEY, validate="1:1")
    limit = d.material.map(lambda m: INFO[m]["detection_limit"])
    measurable = d.gcmc >= limit
    rows = []
    for model in models:
        q = d[model]
        tested = q.notna().groupby(d.material).transform("any")
        failed = q.isna()
        with np.errstate(all="ignore"):
            ln = np.log(q / d.gcmc).abs().where(~failed & (q > 0), np.inf)
            raised = np.log(np.maximum(q, limit) / np.maximum(d.gcmc, limit)).abs().where(~failed, np.inf)
        table = pd.DataFrame(
            {
                "material": d.material,
                "gas": d.gas,
                "loadings": 1,
                "measurable": measurable,
                "large": measurable & (ln > LIMIT),
                "spurious": ~measurable & (failed | (q >= limit)) & (raised > LIMIT),
                "missed": measurable & ~failed & (q < limit) & (raised > LIMIT),
                "deviation": ln.where(measurable),
            }
        )[tested]
        for by in (["material", "gas"], ["material"], ["gas"], []):
            for key, g in table.groupby(by) if by else [((), table)]:
                name = dict(zip(by, key))
                rows.append(
                    {
                        "model": model,
                        "material": name.get("material", "all"),
                        "gas": name.get("gas", "all"),
                        **g[["loadings", "measurable", "large", "spurious", "missed"]].sum().to_dict(),
                        "median_abs_ln": g.deviation.median(),
                    }
                )
    return pd.DataFrame(rows)


def void_gas(row, gases):
    return VOLUME[row.material] / (R * row["T"]) * np.array([row[f"p_{g}"] for g in gases], float)


def retention(states, wide):
    """Inert gas in the bed after evacuation relative to the inert gas in the voids."""
    predicted = wide.set_index(KEY)
    rows = []
    for _, r in states[states.stage == "evacuated"].iterrows():
        voids = void_gas(r, INERTS)
        q = np.array([r[f"q_{g}"] for g in INERTS], float)
        U = np.array([r[f"U_{g}"] for g in INERTS], float)
        has = np.isfinite(q)
        total = voids[has].sum()
        ratio = 1 + q[has].sum() / total
        row = {
            "material": r.material, "state": r.state, "T": r["T"], "RH": r.RH,
            "GCMC": ratio, "U_ln": np.sqrt((U[has] ** 2).sum()) / total / ratio,
        }
        row["used"] = row["U_ln"] <= LIMIT
        row["below_saturation"] = below_saturation(r.material, r.RH)
        for model in ("IAST", "RAST", "selected"):
            values = np.array([predicted[model].get((r.material, r.state, g), np.nan) for g in INERTS])
            row[model] = 1 + values[has].sum() / total
        rows.append(row)
    return pd.DataFrame(rows)


def released_gas(states, wide):
    """Gas released between the evacuated and the heated state of the same cycle."""
    gases = ("CO2",) + INERTS
    predicted = wide.set_index(KEY)
    rows = []
    for (m, model, cycle), pair in states[states.stage != "feed"].groupby(["material", "cycle_model", "cycle"], sort=False):
        pair = pair.set_index("stage")
        if len(pair) < 2:
            continue
        cold, hot = pair.loc["evacuated"], pair.loc["heated"]
        voids = void_gas(cold, gases) - void_gas(hot, gases)

        def content(r):
            q = np.array([r[f"q_{g}"] for g in gases], float)
            return np.r_[q[0], np.nan_to_num(q[1:])]

        released = content(cold) - content(hot) + voids
        U_CO2 = np.hypot(cold.U_CO2, hot.U_CO2)
        used = below_saturation(m, cold.RH) and released[0] >= INFO[m]["detection_limit"] and U_CO2 <= 0.5 * released[0]
        no_inert = released[0] + voids[1:].sum()
        row = {
            "material": m, "cycle_model": model, "cycle": int(cycle), "T_ads": cold["T"], "RH": cold.RH,
            "released_CO2": released[0], "U_CO2": U_CO2, "used": used,
            "converged": cold.status in WELL_CONVERGED and hot.status in WELL_CONVERGED,
            "impurity": released[1:].sum() / released.sum(),
            "impurity_no_inert_adsorption": voids[1:].sum() / no_inert,
            "O2_ppm": 1e6 * released[2] / released.sum(),
        }
        for name in ("IAST", "RAST", "selected"):
            q = [
                sum(s * predicted[name].get((m, r.state, g), 0.0 if np.isnan(r[f"q_{g}"]) else np.nan) for s, r in ((1, cold), (-1, hot)))
                for g in gases
            ]
            amount = np.array(q) + voids
            row[f"impurity_{name}"] = amount[1:].sum() / amount.sum()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    states, wide, models = load()
    errors(states, wide, models).to_csv(ROOT / "results/model_errors.csv", index=False, lineterminator="\n")
    retention(states, wide).to_csv(ROOT / "results/inert_retention.csv", index=False, lineterminator="\n")
    released_gas(states, wide).to_csv(ROOT / "results/released_gas.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
