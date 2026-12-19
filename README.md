# RespiPredict: AI-Powered Forecasting System for Seasonal Influenza in Saudi Arabia

This project forecasts the weekly **influenza test-positivity rate** in Saudi Arabia (WHO FluNet) 1, 2 and 4 weeks
ahead. It compares naive baselines, ARIMA, SARIMAX, Ridge, ElasticNet, Random Forest, LightGBM, histogram gradient
boosting, an LSTM and ensembles (70 candidates per horizon). Every forecast uses only the information available at
the forecast origin. One configuration per horizon is chosen on a separate validation period (2022–2023) and is
evaluated once on the test period (2024–2026). The forecasts come with conformal prediction intervals.

## Reproduce everything

Run all commands from the repository root. The test suite and full pipeline take about 15 minutes on 4 CPU cores.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python experiments/positivity_rate/build_dataset_v2.py           # raw FluNet + weather -> Data Set/v2/
python experiments/positivity_rate/run_experiment.py             # all models, rolling origin, selection on validation
python experiments/positivity_rate/analysis.py                   # bootstrap, peaks, conformal PIs, ablation, SHAP
python experiments/positivity_rate/sensitivity_min_specimens.py  # robustness of the 10-specimen rule
python experiments/positivity_rate/forecast_latest.py            # operational forecast from the last week
python experiments/positivity_rate/make_diagrams.py              # report figures
python -m pytest experiments/positivity_rate/test_no_leakage.py -q   # automated leakage tests

streamlit run dashboard/app.py                                   # dashboard
```

## Design in one paragraph

| Period | Target weeks | Used for |
|---|---|---|
| Training | 2017-01 to 2021-12 | fitting only |
| Validation / calibration | 2022-01 to 2023-12 | choosing the setup of every family and the final model; calibrating static conformal intervals |
| Test | 2024-01 to 2026-07 | reported once, for the configurations chosen on validation |

Inside the validation and test periods, evaluation is rolling origin. At each origin *t*, every model is refitted
only on rows whose target week is ≤ *t*. Imputation, scaling, ARIMA parameters, LSTM normalisation and early
stopping are all computed inside that training fold. The weather anomaly climatology uses only 2010–2018 (NOAA)
and 2019–2021 (Open-Meteo). `test_no_leakage.py` checks each of these rules automatically.

## Layout

| Path | Content |
|---|---|
| `experiments/positivity_rate/` | the final pipeline (config, features, models, experiment, analysis, tests) |
| `experiments/positivity_rate/results/` | every table and figure quoted in the report |
| `experiments/positivity_rate/figures/` | architecture, split timeline and LSTM diagrams |
| `experiments/positivity_rate/RESULTS_FOR_REPORT_AR.md` | results summary mapped to the supervisor's comments |
| `dashboard/` | Streamlit dashboard; screenshots are in `dashboard/screenshots/` |
| `notebooks/respipredict-ai-v3.ipynb` | the same pipeline as one Kaggle notebook (how to upload: `notebooks/README.md`) |
| `Data Set/` | raw WHO FluNet export, weekly weather, the final dataset `v2/flu_weekly_v2.csv` |
| root `*.py` (`train_lstm.py`, `train_random_forest.py`, ...) | **v1 scripts, superseded** (they leak future information; kept only for the record) |

## Final results (test period 2024-01 to 2026-07, 133 weeks per horizon)

| h | Selected on validation | Test MAE (pp) | Persistence MAE | Skill | Block-bootstrap 95% CI of the difference | p (bootstrap / DM) |
|---|---|---|---|---|---|---|
| 1 | Random Forest (F3, change target, weighted) | 1.65 | 1.80 | +8.4% | [-0.36, +0.01] | 0.13 / 0.06 |
| 2 | Ensemble (all6, mean of best three) | 2.70 | 2.57 | -5.1% | [-0.17, +0.45] | 0.39 / 0.38 |
| 4 | SARIMAX (ARIMA(2,0,1) + 2 Fourier pairs) | 4.41 | 4.25 | -3.6% | [-0.88, +1.17] | 0.78 / 0.80 |

No selected model is significantly better than persistence on the test period. Weather anomalies add no robust skill,
and all models reach the epidemic peak about h weeks late. The full report is `Docs/CHAPTER 1-7 v8 (clean).docx`
(tracked-changes version alongside it).
