"""Effect of omitted gases and of intermediate heating on the cycle performance."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dacmix import MATERIALS
from dacmix.cycle import P_ATM, R, Y_CO2, void_volume

PRODUCT_LIMIT = 0.01
RESIDUAL_LIMIT = 1e-6
O2_LIMIT = 40.0
INFO = json.loads((ROOT / "data/materials.json").read_text())


def humid_below_saturation(d, material):
    return (d.RH > 0) & ((d.RH < 0.7) | (material in ("CALF-20", "Mg-MOF-74")))


def oxygen(d):
    """O2 in the dry product (ppm)."""
    return 1e6 * d.product_O2 * d.dry_purity / d.product_CO2


def omission(material, model, name, full, simple):
    a, b = full.product_CO2, simple.product_CO2
    valid = humid_below_saturation(full, material) & (full.residual < RESIDUAL_LIMIT) & (simple.residual < RESIDUAL_LIMIT)
    either = valid & ((a >= PRODUCT_LIMIT) | (b >= PRODUCT_LIMIT))
    both = valid & (a >= PRODUCT_LIMIT) & (b >= PRODUCT_LIMIT)
    feeds = full.T_ads.astype(str) + "/" + full.RH.astype(str)
    ln_product = np.log(b.clip(lower=PRODUCT_LIMIT) / a.clip(lower=PRODUCT_LIMIT))
    ln_feed = np.log(simple.feed_CO2 / full.feed_CO2).abs()
    return {
        "material": material, "model": model, "description": name,
        "conditions": int(either.sum()), "feeds": feeds[either].nunique(),
        "product": a[either].median(), "product_simplified": b[either].median(),
        "product_change": (b - a)[either].median(), "product_factor": np.exp(ln_product[either].median()),
        "conditions_both": int(both.sum()), "feeds_both": feeds[both].nunique(),
        "feed_change_factor": np.exp(ln_feed[both].groupby(feeds[both]).first().median()),
        "impurity": (1 - full.dry_purity).clip(lower=1e-4)[both].median(),
        "impurity_simplified": (1 - simple.dry_purity).clip(lower=1e-4)[both].median(),
        "purity_change_points": 100 * (simple.dry_purity - full.dry_purity)[both].median(),
        "energy_factor": np.exp(np.log(simple.energy_MJ_per_kg / full.energy_MJ_per_kg)[both].median()),
        "O2_ppm": oxygen(full)[both].median(), "O2_ppm_simplified": oxygen(simple)[both].median(),
        "share_O2_limit": (oxygen(full)[both] <= O2_LIMIT).mean(),
        "share_O2_limit_simplified": (oxygen(simple)[both] <= O2_LIMIT).mean(),
    }


def heating(material, model, d):
    """Paired change from no intermediate heating to dT, at equal feed, desorption temperature and vacuum."""
    keys = ["T_ads", "RH", "T_des", "P_vac"]
    content = d.feed_CO2 + void_volume(INFO[material]["density"]) * Y_CO2 * P_ATM / (R * d.T_ads)
    d = d.assign(recovery=d.product_CO2 / content, vent=d.vent_CO2 / content)
    d = d[humid_below_saturation(d, material)]
    valid = (d.residual < RESIDUAL_LIMIT) & (d.product_CO2 >= PRODUCT_LIMIT)
    d = d[valid.groupby([d[k] for k in keys]).transform("all")].set_index(keys)
    start = d[d.dT_intermediate == 0]
    rows = []
    for dT in (10.0, 25.0, 45.0):
        end = d[d.dT_intermediate == dT].loc[start.index]
        for P in (0.0, 1e3, 3e3, 1e4):
            on = np.ones(len(start), bool) if P == 0 else start.index.get_level_values("P_vac") == P
            a, b = start[on], end[on]
            rows.append(
                {
                    "material": material, "model": model, "dT": dT, "P_vac": P or "all", "conditions": len(a),
                    "recovery_points": 100 * (b.recovery - a.recovery).median(),
                    "vent_points": 100 * (b.vent - a.vent).median(),
                    "purity_points": 100 * (b.dry_purity - a.dry_purity).median(),
                    "energy_factor": (b.energy_MJ_per_kg / a.energy_MJ_per_kg).median(),
                }
            )
    return rows


def main():
    effects, heated = [], []
    for material in MATERIALS:
        table = pd.read_csv(ROOT / f"results/cycles/{material}.csv")
        for model, d in table.groupby("model", sort=False):
            cases = {name: c.set_index("cycle") for name, c in d.groupby("description", sort=False)}
            full = cases.pop("five gases")
            effects += [omission(material, model, name, full, simple) for name, simple in cases.items()]
            heated += heating(material, model, full)
    pd.DataFrame(effects).to_csv(ROOT / "results/omitted_gases.csv", index=False, lineterminator="\n")
    pd.DataFrame(heated).to_csv(ROOT / "results/intermediate_heating.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    with np.errstate(divide="ignore", invalid="ignore"):
        main()
