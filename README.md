# RespiPredict-AI

**AI-Powered Predictive Model for Early Detection and Personalized Management of Seasonal
Respiratory Illnesses in Saudi Arabia**
Qassim University — College of Computer, Information Technology Dept.

Weekly forecasting of confirmed influenza cases (`INF_ALL`) in Saudi Arabia from real WHO FluNet
surveillance data joined with real weather observations. Three models are compared on identical
held-out weeks: ARIMA, Random Forest and an LSTM.

> **v2 supersedes v1.** A supervisor review (Oct 2026) found target leakage in v1 and asked for
> `positivity_rate` as the target instead of raw counts. The v1 numbers below are kept for the
> record but are **inflated by leakage** — read `Docs/SUPERVISOR_ANSWERS_v2.md` and the v2 section
> first.

## v2 — leakage-free, target = weekly positivity rate

Task definition: **forecast `positivity_rate(t) = INF_ALL(t) / SPEC_PROCESSED_NB(t)` using only
information observable up to week t-1** (the calendar excepted). Every surveillance feature is
shifted ≥ 1 week and an automated audit in `build_dataset_v2.py` re-derives each feature from the
raw series to prove it.

**What v1's leakage was worth** (Random Forest, target INF_ALL, identical 100 test weeks):

| variant | MAE (cases/week) | R² |
|---|---|---|
| v1 as published — two same-week leaks | 17.42 | 0.9089 |
| only the rolling-mean leak | 18.48 | 0.8862 |
| only the same-week positivity leak | 18.11 | 0.9097 |
| **no leakage, everything lagged** | **20.55** | **0.8830** |

v1 fed `positivity_rate(t)` (the target ÷ that week's specimen count) *and* a 4-week rolling mean
whose window ended at week t, so the target sat inside a feature. Closing both costs 3.13 cases/week
of MAE and 0.026 R².

**v2 results** (train 341 weeks 2018-01-01 → 2024-11-18, test 86 weeks 2024-11-25 → 2026-07-13):

| model | MAE (percentage points) | R² | skill vs persistence |
|---|---|---|---|
| **Ridge regression** | **1.98** | **0.911** | **+9.8%** |
| Random Forest | 2.08 | 0.897 | +5.3% |
| *Persistence (last week)* | *2.20* | *0.873* | *baseline* |
| ARIMA(2,0,2) walk-forward | 2.48 | 0.845 | −13.0% |
| LSTM (window 8w) | 5.10 | 0.087 | −132% |
| *Week-of-year climatology* | *5.16* | *0.443* | *−135%* |
| *Seasonal naive (last year)* | *6.41* | *−0.178* | *−191%* |

Positivity has a 0.880 lag-1 autocorrelation, so a high R² proves little — beating persistence does.
At one week ahead the margin is thin; the models earn their place further out:

| horizon | Persistence R² | Random Forest R² | Ridge R² |
|---|---|---|---|
| 1 week | 0.873 | 0.896 | **0.911** |
| 2 weeks | 0.676 | 0.764 | **0.804** |
| 4 weeks | 0.063 | **0.477** | 0.431 |

Reproduce with `python build_dataset_v2.py && python train_models_v2.py && python export_excel_v2.py`.

## v1 results (superseded — leakage-inflated) — 100 held-out weeks, 2024-08-19 → 2026-07-13

| Model | MAE (cases/week) | RMSE | R² |
|---|---|---|---|
| **Random Forest** (300 trees, depth 8) | **17.67** | **30.75** | **0.9077** |
| ARIMA(2,1,2), walk-forward | 20.92 | 34.00 | 0.8871 |
| LSTM (1 layer, 32 units, window 8w) | 31.15 | 56.01 | 0.6937 |

Random Forest wins: lag-1 and the 4-week rolling mean carry most of the signal, with week-of-year
supplying the seasonal shape. ARIMA is close behind because its one-step-ahead walk-forward
re-anchors on the newest observed week. The LSTM trails — ~330 training sequences is simply not
enough data for a recurrent network to beat feature-engineered trees here.

## Pipeline

```
clean_data.py                  WHO FluNet export -> cleaned weekly surveillance
clean_weather_data.py          5.4 GB NOAA hourly archive -> weekly national temp/humidity
fill_weather_gap_openmeteo.py  fills the weeks NOAA stops covering
build_modeling_dataset.py      continuous week calendar, lags/rolling, 80/20 chronological split
train_arima.py                 ARIMA(2,1,2) walk-forward baseline
train_random_forest.py         Random Forest + cyclical week encoding
train_lstm.py                  PyTorch LSTM (scaler fit on train only)
export_excel_report.py         everything above -> Reports/RespiPredict_Report.xlsx
```

Run them in that order from the repository root.

## Deliverables

| Path | What it is |
|---|---|
| `Docs/SUPERVISOR_ANSWERS_v2.md` | Technical answers to every supervisor question, with the numbers behind each one |
| `Reports/RespiPredict_v2_Report.xlsx` | v2 workbook: answers summary, leakage ablation, model comparison, horizons, predictions, row accounting, per-column missing-value log |
| `build_dataset_v2.py` / `train_models_v2.py` | v2 pipeline: leakage-audited dataset + leak ablation, baselines and horizon study |
| `Reports/RespiPredict_Report.xlsx` | One workbook: Overview, Model_Comparison (live formulas), Predictions + chart, Yearly_Summary + chart, the full modeling table, cleaned WHO rows, weekly weather, and a bilingual data dictionary |
| `notebooks/respipredict_kaggle.ipynb` | Self-contained Kaggle notebook: cleans, builds features, trains all three models, plots, and exports the same Excel report to `/kaggle/working/` |
| `Data Set/*_test_predictions.csv` | Per-model predictions on the held-out weeks |
| `lstm_flu_model.pt` | Trained LSTM weights |

### Running the notebook on Kaggle

1. New Notebook → **+ Add Input** → upload / attach this repo's `Data Set` folder
   (at minimum `saudi_influenza_who_2015_2026.csv` and `saudi_weather_weekly.csv`).
2. Run all. Paths resolve automatically under `/kaggle/input/`.
3. Download `RespiPredict_Report.xlsx` from the **Output** tab.

## Data integrity rules this project follows

(v2 tightens these — see `Docs/SUPERVISOR_ANSWERS_v2.md` §6 for the full missing-value policy.)

- **Real data only** — no fabricated environmental variables. The original schema called for
  PM2.5/PM10; no real Saudi air-quality dataset was available, so those columns were dropped rather
  than invented.
- The 3 weeks missing in 2020 (COVID reporting gap) are linearly interpolated from real neighbours.
- Weather weeks with no station coverage are forward-filled **and flagged** (`weather_is_filled`).
- RSV surveillance only becomes real from ~2022 (`rsv_surveillance_active`); earlier zeros are not
  confirmed true zeros.
- Weekly granularity — the native resolution of the WHO source. No daily series is invented.
- The train/test split is chronological (no shuffling), and the LSTM scaler is fit on training data
  only, so no future information leaks into training.

## Requirements

`pandas`, `numpy`, `scikit-learn`, `statsmodels`, `torch`, `matplotlib`, `openpyxl`
