import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dacmix import GASES, MATERIALS
from dacmix.cycle import Cycle, conditions
from dacmix.isotherms import Isotherm, iast
from dacmix.models import available, load_model

AIR = np.array([42.6, 300.0, 78600.0, 21090.0, 936.0])


def test_iast_equals_extended_langmuir():
    b = np.array([2e-3, 5e-6, 3e-6, 4e-6, 8e-4])
    p = np.array([42.0, 7.8e4, 2.1e4, 9.3e2, 1.5e3])
    q, _, _ = iast([Isotherm([3.0], [v], [0.0], [1.0], 298.0) for v in b], p)
    assert q == pytest.approx(3.0 * b * p / (1 + b @ p), rel=1e-9)


@pytest.mark.parametrize("material,name", [(m, n) for m in MATERIALS for n in available(m)])
def test_cross_derivatives_are_symmetric(material, name):
    model = load_model(material, name)
    h = 1e-4
    J = np.empty((5, 5))
    for j in range(5):
        step = np.ones(5)
        step[j] = np.exp(h)
        J[:, j] = (model(298.0, AIR * step) - model(298.0, AIR / step)) / (2 * h)
    assert np.abs(J - J.T).max() < 1e-4 * np.abs(J).max()


@pytest.mark.parametrize("material", MATERIALS)
def test_stored_predictions(material):
    states = pd.read_csv(ROOT / "data/gcmc/process_states.csv").query("material == @material").iloc[::6]
    stored = pd.read_csv(ROOT / "results/model_predictions.csv").set_index(["material", "state", "gas"])
    for name in available(material):
        model = load_model(material, name)
        column = "PINN-base" if name == "PINN-VST" else name
        for _, r in states.iterrows():
            q = model(r["T"], r[[f"p_{g}" for g in GASES]].to_numpy(float))
            for g, value in zip(GASES, q):
                if (material, r.state, g) in stored.index:
                    assert value == pytest.approx(stored.loc[(material, r.state, g), column], rel=1e-8)


@pytest.mark.parametrize("material,description", [("SIFSIX-3-Ni", "five gases"), ("UiO-66", "no inert gases")])
def test_stored_cycle(material, description):
    stored = pd.read_csv(ROOT / f"results/cycles/{material}.csv").query("model == 'IAST' and description == @description")
    stored = stored.set_index("cycle").loc[300]
    result = Cycle(material, "IAST", description).run(*conditions()[300])
    for key in ("feed_CO2", "product_CO2", "product_N2", "dry_purity", "heat", "work"):
        assert result[key] == pytest.approx(stored[key], rel=1e-5)
