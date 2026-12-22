# Five-component adsorption models for humid direct air capture

Code and data for *Gas omission and mixture model errors in humid direct air capture: a five-component study across seven metal–organic frameworks* (E. Munandar, T. Tokumasu, Deendarlianto and N. Nasruddin).

The repository contains mixture adsorption models for CO2, H2O, N2, O2 and Ar in CALF-20, KAUST-7, KEN-KENVOR, MOF-303, Mg-MOF-74, SIFSIX-3-Ni and UiO-66, an equilibrium temperature–vacuum swing cycle, and the GCMC loadings used to fit and test the models.

## Contents

| Path | Content |
|---|---|
| `dacmix/` | Isotherms, IAST, RAST, vacancy solution, PINN correction, cycle |
| `scripts/` | Cycle runs and evaluation |
| `data/isotherms`, `data/parameters` | Fitted parameters |
| `data/gcmc` | Pure isotherms, mixture training set, process states |
| `data/raspa` | Framework, force field and one example input per material (RASPA3) |
| `results/` | Predictions, cycles, evaluation tables |
| `tests/` | Consistency tests |

## Installation

Python 3.11 or later.

```
pip install -r requirements.txt
python -m pytest tests
```

## Use

```python
import numpy as np
from dacmix.models import load_model
from dacmix.cycle import Cycle

model = load_model("CALF-20")                                  # selected model of the material
q = model(298.0, np.array([42.6, 300.0, 78600.0, 21090.0, 936.0]))   # Pa -> mol/kg

result = Cycle("KEN-KENVOR", "RAST", "no H2O").run(T_ads=273.0, rh=0.5, T_des=373.0, P_vac=1e3, dT_intermediate=45.0)
```

Gases are ordered CO2, H2O, N2, O2, Ar. The descriptions of the adsorbed phase are `five gases`, `O2 and Ar as N2`, `no inert gases` and `no H2O`.

```
python scripts/run_cycles.py CALF-20 --model RAST --jobs 8 --output cycles.csv
python scripts/evaluate_models.py
python scripts/evaluate_cycles.py
python scripts/evaluate_sensitivity.py --jobs 4
```

`run_cycles.py` computes the 768 conditions of one material; `--every 50` runs a subset. The evaluation scripts write the tables in `results/`, except `water_isotherm.csv`, `co2_error_location.csv` and `selection_rules.csv`, which are supplied as results only.

## Models

| Name | Model | Parameters |
|---|---|---|
| `IAST` | Ideal adsorbed solution theory | all materials |
| `RAST` | Real adsorbed solution theory, ten gas pairs | all materials |
| `VST` | Vacancy solution theory | Mg-MOF-74 |
| `PINN-IAST` | Neural correction of the IAST potential | KAUST-7, MOF-303 |
| `PINN-VST` | Neural correction of the vacancy solution potential | Mg-MOF-74 |

`results/model_predictions.csv` also lists dual-site IAST (`DS-IAST`), the extended dual-site Langmuir model (`DS-Langmuir`), a Gaussian process (`GP`), a neural network (`ANN`), neural corrections of the best analytical model (`ANN-base`, `PINN-base`) and RAST with a neural excess function (`ML-RAST`). `PINN-base` is `PINN-VST` in Mg-MOF-74. An empty cell means that the model was not fitted or gave no result.

`data/parameters/rast_subsets.csv` gives the parameters `p1`, `p2`, ... of RAST fitted to 25, 50, 100, 200 and all training states, in the order of `*_rast.json`. The fits to all states are a control with the starting points of the subsets and can differ from `*_rast.json`.

The fitted parameters are supplied. The fitting, training and plotting scripts, the separate random test set, the cycles with exchanged initial loadings (Figures 5 and 8) and the GCMC density maps (Figure 11) are not included.

## Data

Temperatures are in K, pressures in Pa, loadings and amounts in mol/kg, heat and work in kJ/kg, density in kg/m3. `U` is the half-width of the 95 % confidence interval of a GCMC loading. The detection limit in `data/materials.json` is two molecules per simulation box.

| File | Columns |
|---|---|
| `gcmc/pure_*.csv` | gas, T, p, q, U, status |
| `gcmc/mixtures_*.csv` | state, cross-validation fold, T, p, q, U, status |
| `gcmc/process_states.csv` | stage (feed, evacuated, heated), cycle that gave the state, T, nominal RH, p, q, U, status |

`RH` is relative to the saturation pressure of the water model. `status` is the convergence of the run: `converged`, `noise-limited`, `small drift`, `drift` or `not converged`. An empty loading was not determined.

| Result | Content |
|---|---|
| `cycles/*.csv` | Performance of 768 conditions per model and description |
| `model_errors.csv` | Large deviations (abs ln > 0.25), spurious and missed loadings |
| `inert_retention.csv` | Inert gas in the bed after evacuation relative to the voids |
| `released_gas.csv` | Dry impurity and O2 of the released gas from GCMC loadings |
| `omitted_gases.csv` | Effect of the simplified descriptions, medians over humid feeds below saturation |
| `intermediate_heating.csv` | Paired effect of intermediate heating |
| `training_size.csv` | Errors of RAST at the process states after a fit to fewer training states |
| `joint_effect.csv` | Deviation of the inert-gas retention from GCMC per model and description |
| `water_isotherm.csv` | Errors of IAST with the fitted water isotherm and with pure GCMC water loadings |
| `co2_error_location.csv` | CO2 deviations in cross-validation by temperature, water and CO2 loading |
| `selection_rules.csv` | Selected model and its errors at the process states for other selection rules |

These five tables were calculated after the process states were known. Loadings in `co2_error_location.csv` are relative to the largest pure GCMC loading; `dry` means without water.

In `cycles/*.csv`, `residual` is the largest relative residual of the mass balances. The evaluation uses cycles with a residual below 1e-6 and a CO2 product of at least 0.01 mol/kg.
