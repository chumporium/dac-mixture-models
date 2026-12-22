"""Errors of RAST fitted to fewer mixture states, and joint effect of omitted gases and mixture model."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dacmix import GASES, MATERIALS
from dacmix.cycle import R
from dacmix.models import PRESENT, load_model, load_rast, simplify
from evaluate_models import INFO, LIMIT, VOLUME, load, retention

MODELS = ("IAST", "RAST", "selected")


def subset_errors(fit, states):
    """Large deviations and spurious loadings at the process states, as in evaluate_models.py."""
    parameters = fit.filter(regex=r"^p\d+$").dropna().to_numpy(float)
    model = load_rast(fit.material, fit.form, parameters)
    limit = INFO[fit.material]["detection_limit"]
    large = spurious = 0
    for _, r in states[states.material == fit.material].iterrows():
        gcmc = r[[f"q_{g}" for g in GASES]].to_numpy(float)
        q = model(r["T"], r[[f"p_{g}" for g in GASES]].to_numpy(float))
        q = np.full(5, np.nan) if q is None else q
        with np.errstate(all="ignore"):
            deviation = np.where(q > 0, np.abs(np.log(q / gcmc)), np.inf)
            raised = np.where(np.isfinite(q), np.abs(np.log(np.maximum(q, limit) / np.maximum(gcmc, limit))), np.inf)
        measurable = gcmc >= limit
        below = np.isfinite(gcmc) & ~measurable
        large += int((measurable & (deviation > LIMIT)).sum())
        spurious += int((below & ~(q < limit) & (raised > LIMIT)).sum())
    return {"material": fit.material, "states": fit.states, "subset": fit.subset, "large": large, "spurious": spurious, "errors": large + spurious}


def joint_effect(states):
    """Median absolute ln deviation of the inert-gas retention from GCMC after evacuation."""
    _, wide, _ = load()
    reference = retention(states, wide)
    reference = reference[reference.used & reference.below_saturation].set_index(["material", "state"])
    rows = []
    for material in MATERIALS:
        chosen = states[(states.material == material) & states.state.isin(reference.loc[material].index)]
        for name in MODELS:
            full = load_model(material, name)
            for description in PRESENT:
                model = simplify(full, description)
                ln = []
                for _, r in chosen.iterrows():
                    p = r[[f"p_{g}" for g in GASES]].to_numpy(float)
                    voids = VOLUME[material] * p[2:].sum() / (R * r["T"])
                    ln.append(abs(np.log((1 + model(r["T"], p)[2:].sum() / voids) / reference.GCMC[material, r.state])))
                rows.append(
                    {"material": material, "model": name, "description": description, "states": len(ln), "median_abs_ln": np.median(ln), "max_abs_ln": np.max(ln)}
                )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    jobs = parser.parse_args().jobs
    states = pd.read_csv(ROOT / "data/gcmc/process_states.csv")
    fits = pd.read_csv(ROOT / "data/parameters/rast_subsets.csv", dtype={"states": str})
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(partial(subset_errors, states=states), [fit for _, fit in fits.iterrows()], chunksize=8))
    pd.DataFrame(rows).to_csv(ROOT / "results/training_size.csv", index=False, lineterminator="\n")
    joint_effect(states).to_csv(ROOT / "results/joint_effect.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
