# RespiPredict-AI

**AI-Powered Predictive Model for Early Detection and Personalized Management of Seasonal
Respiratory Illnesses in Saudi Arabia**
Qassim University — College of Computer, Information Technology Dept.

Weekly forecasting of confirmed influenza cases (`INF_ALL`) in Saudi Arabia from real WHO FluNet
surveillance data joined with real weather observations. Three models are compared on identical
held-out weeks: ARIMA, Random Forest and an LSTM.

## Results (100 held-out weeks, 2024-08-19 → 2026-07-13)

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
