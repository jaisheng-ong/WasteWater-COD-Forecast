# wasteWater_model — Pre-trained Extra Trees Pipeline (PyCaret)

Predicts **AT_COD** (Aeration Tank Chemical Oxygen Demand) for wastewater discharge compliance monitoring.  
Trained on 15 process variables plus two leakage-free features derived from past AT_COD (Kalman filter + ARIMA) (866 training days; tested on the last 97 days, chronological 90/10 split).  
Holdout result: **R² 0.9548, MAE 1.36 mg/L** (tuned Extra Trees via PyCaret).

> **Read with the paper:** on the same 97 test days, simply predicting yesterday's COD scores R² 0.955 (MAE 1.38 mg/L). This model is about as accurate as that naive forecast, not better. See the paper for details.

---

## What's in this folder

| File | Description |
|---|---|
| `wasteWater_model.pkl` | Complete PyCaret pipeline — preprocessing transforms + trained Extra Trees model, all in one file |

PyCaret bundles the full preprocessing pipeline (imputation, scaling, etc.) together with the model into a single `.pkl` file, so no extra steps are needed before calling `predict_model`.

---

## Requirements

Python 3.9–3.11 (tested on 3.9). From inside this folder, install everything with one command:

```bash
pip install -r requirements.txt
```

Using a fresh virtual environment is recommended:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

The `.pkl` was saved with PyCaret 3.2.0 and scikit-learn 1.2.2, so these exact versions are pinned.

---

## Steps to use

### 1. Make sure your dataset has the following 18 columns

| # | Column | Description |
|---|---|---|
| 1 | `AT_COD` | **Target** — Aeration tank COD (mg/L). Include for metric comparison; omit for blind prediction. |
| 2 | `AT_Inflow` | Aeration tank inflow rate |
| 3 | `AT_FM_Ratio` | Food-to-microorganism ratio |
| 4 | `AT_MLSS` | Mixed liquor suspended solids |
| 5 | `AT_Temp` | Aeration tank temperature |
| 6 | `AT_Aeration_Rate` | Aeration rate |
| 7 | `AT_Conductivity` | Conductivity in aeration tank |
| 8 | `ET_Phenol` | Equalization tank phenol |
| 9 | `ET_OP` | Equalization tank orthophosphate |
| 10 | `ET_NH₄-N` | Equalization tank ammonia nitrogen |
| 11 | `ET_pH` | Equalization tank pH |
| 12 | `PWT_COD` | Process wastewater tank (PWT) COD |
| 13 | `PostWAO_COD` | COD after wet air oxidation (WAO) |
| 14 | `PWT_Flow` | Process wastewater tank direct flow |
| 15 | `WAO_Flow` | Wet air oxidation process flow |
| 16 | `BM_ratio` | Beneficial microbial ratio (swimming + stalked ciliates + rotifers / all microbes) |
| 17 | `AT_CODKSp1` | Kalman-filtered AT_COD level from data up to the previous day |
| 18 | `AT_CODKSp2` | ARIMA one-day-ahead forecast of the Kalman-smoothed AT_COD series |

> **Note on `AT_CODKSp1` / `AT_CODKSp2`:** These are computed from past AT_COD values only (walk-forward Kalman filter and ARIMA, see paper Section II-C) used as engineered features. They must be generated from your AT_COD time series using the same Kalman + ARIMA pipeline before calling `predict_model`.

> **Note on `AT_COD`:** This is the target variable. You can include it (for evaluation/metric reporting) or leave it out entirely (for blind real-world prediction) — PyCaret handles both cases automatically.

### 2. Copy `wasteWater_model.pkl` to your working directory

```
your_project/
├── wasteWater_model.pkl
└── predict.py
```

### 3. Run the following code

```python
import pandas as pd
from pycaret.regression import load_model, predict_model

# ── Load the pipeline ─────────────────────────────────────────────────────────
loaded_model = load_model('wasteWater_model')

# ── Prepare your data ─────────────────────────────────────────────────────────
# CSV must have the columns listed above.
# AT_COD is optional — include it only if you want to compare against actuals.
unseen_data = pd.read_csv('your_new_data.csv')

# ── Predict ───────────────────────────────────────────────────────────────────
predNew = predict_model(loaded_model, data=unseen_data)
print(predNew[['AT_COD', 'prediction_label']].head(10))
```

### Output

`predict_model` returns the original DataFrame with one extra column appended:

| Column | Description |
|---|---|
| `prediction_label` | Model's predicted AT_COD (mg/L) |

All original columns (including `AT_COD` if provided) are preserved as-is.

---

## Model architecture

| Parameter | Value |
|---|---|
| Algorithm | Extra Trees Regressor |
| Optimization | PyCaret `tune_model` (random search) |
| PyCaret preprocessing | PyCaret 3.2.0 defaults (mean imputation; no scaling) |
| Train / Test split | 90 / 10 (chronological) |
| Input features | 17 (15 process variables + 2 derived COD features) |
| Target | AT_COD |
| Holdout R² / MAE | 0.9548 / 1.36 mg/L |
