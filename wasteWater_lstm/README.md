# wasteWater_lstm — Pre-trained LSTM Pipeline

Predicts **AT_COD** (Aeration Tank Chemical Oxygen Demand) for wastewater discharge compliance monitoring.  
Trained on 15 process variables plus two leakage-free features derived from past AT_COD (Kalman filter + ARIMA) (865 training days; tested on the last 97 days, chronological 90/10 split).  
Holdout result of **this saved model: R² 0.884, MAE 2.58 mg/L** (last 97 days).

> This file comes from a separate training run of the same configuration. The paper's actual-vs-predicted figure uses an earlier, unsaved run (R² 0.931, MAE 1.84 mg/L). LSTM training varies from run to run: across five random seeds the paper reports R² 0.874–0.950. The best Optuna trial reached R² 0.946, but that search was scored on the test days, so it is optimistic.

---

## What's in this folder

| File | Description |
|---|---|
| `pipeline.pkl` | Fitted `MinMaxScaler` objects + all pipeline metadata (joblib) |
| `lstm_model.keras` | Trained Keras LSTM weights and architecture |

Both files must be present in the same folder for the pipeline to load correctly.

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

The `.keras` file was saved with Keras 3, so it needs TensorFlow 2.16 or newer (it will not load with TensorFlow 2.15 or older). The scalers in `pipeline.pkl` were saved with scikit-learn 1.2.2.

---

## Steps to use

### 1. Make sure your dataset has the following 18 columns (in this exact order)

| # | Column | Description |
|---|---|---|
| 1 | `AT_Inflow` | Aeration tank inflow rate |
| 2 | `AT_FM_Ratio` | Food-to-microorganism ratio |
| 3 | `AT_MLSS` | Mixed liquor suspended solids |
| 4 | `AT_Temp` | Aeration tank temperature |
| 5 | `AT_Aeration_Rate` | Aeration rate |
| 6 | `AT_Conductivity` | Conductivity in aeration tank |
| 7 | `ET_Phenol` | Equalization tank phenol |
| 8 | `ET_OP` | Equalization tank orthophosphate |
| 9 | `ET_NH₄-N` | Equalization tank ammonia nitrogen |
| 10 | `ET_pH` | Equalization tank pH |
| 11 | `PWT_COD` | Process wastewater tank (PWT) COD |
| 12 | `PostWAO_COD` | COD after wet air oxidation (WAO) |
| 13 | `PWT_Flow` | Process wastewater tank direct flow |
| 14 | `WAO_Flow` | Wet air oxidation process flow |
| 15 | `BM_ratio` | Beneficial microbial ratio (swimming + stalked ciliates + rotifers / all microbes) |
| 16 | `AT_CODKSp1` | Kalman-filtered AT_COD level from data up to the previous day |
| 17 | `AT_CODKSp2` | ARIMA one-day-ahead forecast of the Kalman-smoothed AT_COD series |
| 18 | `AT_COD` | **Target — must be the last column.** The model also uses the *previous* day's AT_COD as an input, so every row except the one being predicted needs its real value. Only the last (target) row may be `0`. |

> **Note:** The pipeline uses a lag window of 1 day (`n_in=1`), so it needs at least **2 rows** to produce a prediction. The first row is always dropped during windowing.

### 2. Copy `pipeline.pkl` and `lstm_model.keras` to your working directory

```
your_project/
├── wasteWater_lstm/
│   ├── pipeline.pkl
│   └── lstm_model.keras
└── predict.py
```

### 3. Run the following code

```python
import pandas as pd
import joblib
from keras.models import load_model as _keras_load

# ── Paste the load_model helper (or import it from LSTM.ipynb) ───────────────
def load_model(name):
    pipeline        = joblib.load(f'{name}/pipeline.pkl')
    pipeline.model_ = _keras_load(f'{name}/lstm_model.keras')
    print(f"Transformation pipeline and model loaded from '{name}/'")
    return pipeline

# ── Load the pipeline ─────────────────────────────────────────────────────────
loaded_model = load_model('wasteWater_lstm')

# ── Prepare your data ─────────────────────────────────────────────────────────
# CSV must have the 18 columns listed above, in order, with AT_COD last.
# If AT_COD is unknown for a row, set it to 0.
unseen_data = pd.read_csv('your_new_data.csv')

# ── Predict ───────────────────────────────────────────────────────────────────
predNew = loaded_model.predict(unseen_data)
print(predNew[['AT_COD', 'prediction_label']].head(10))
```

### Output

The `predict()` call returns a DataFrame with two columns:

| Column | Description |
|---|---|
| `AT_COD` | Actual value from your input (ground truth if known, else `0`) |
| `prediction_label` | Model's predicted AT_COD (mg/L) |

---

## Model architecture

| Parameter | Value |
|---|---|
| Architecture | LSTM → Dense(1) |
| LSTM units | 89 |
| Epochs | 115 |
| Batch size | 32 |
| Loss function | MAE |
| Lag window (`n_in`) | 1 day |
| Train / Test split | 90 / 10 (chronological) |
| Holdout R² / MAE (this saved model) | 0.884 / 2.58 mg/L |
