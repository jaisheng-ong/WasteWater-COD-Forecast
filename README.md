# Industrial Wastewater COD Prediction: Temporal Features vs. Deep Learning

[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](LICENSE)

**Paper (preprint, PDF):** https://jaisheng-ong.github.io/WasteWater-COD-Forecast/main.pdf

*Temporal Feature Engineering versus Deep Learning for Soft Sensing of Aeration-Tank COD: A Leakage-Controlled Benchmark on Industrial Wastewater Data*. Ong Jai Sheng, College of Engineering and Applied Science, University of Cincinnati.

This repository contains the paper source and the two trained models from the study. The models predict the next day's chemical oxygen demand in the aeration tank (`AT_COD`) of an industrial wastewater treatment plant.

## Key findings

- **Shuffled cross-validation is misleading on this data.** Extra Trees scored R² 0.905 under shuffled 10-fold cross-validation, but only 0.190 on a chronological holdout.
- **The process sensors alone carry little signal.** Accuracy comes from features built from past COD: a Kalman-filtered level and an ARIMA forecast, both computed only from data before the prediction day.
- **Naive persistence is as good as the best model.** On the 97-day holdout, Extra Trees reached R² 0.955 (MAE 1.36 mg/L). Predicting "same as yesterday" also reached R² 0.955 (MAE 1.38 mg/L).
- **The LSTM did not beat Extra Trees.** Across five random seeds it scored R² 0.874–0.950 and took about 20× longer to train.

## Repository contents

| Path | Contents |
|---|---|
| `main.tex`, `assets/` | Paper source and figures. GitHub Actions builds the PDF and publishes it to the link above. |
| [`wasteWater_model/`](wasteWater_model/) | Tuned Extra Trees pipeline (PyCaret 3.2.0), with usage instructions |
| [`wasteWater_lstm/`](wasteWater_lstm/) | LSTM pipeline (Keras), with usage instructions |

The plant data are confidential and are not included. The models need the 15 process variables plus the two derived COD features described in the paper (Section II-C) and in each model folder's README.

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/jaisheng-ong/wastewater-cod-forecast?utm_source=readme&utm_medium=badge)

## License

© 2026 Ong Jai Sheng. Licensed under [CC BY-NC-ND 4.0](LICENSE). You may share this work unchanged, for non-commercial purposes, **with citation**. Commercial use and distributing modified versions require the author's written permission.
