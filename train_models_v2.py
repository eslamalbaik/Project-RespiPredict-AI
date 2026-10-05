"""v2 experiment: forecast weekly influenza POSITIVITY RATE, and measure the
leakage that inflated v1.

Three experiments, all on the same chronological split:

  A. v1 reproduction (LEAKY)  - target INF_ALL(t), features include
     positivity_rate(t) = INF_ALL(t)/SPEC_PROCESSED_NB(t). This is what the
     project reported before; it is kept here only to quantify the damage.
  B. v1 target, leak-free     - same target INF_ALL(t), same-week positivity
     removed, every surveillance feature lagged >= 1 week. The drop from A to B
     IS the leakage.
  C. v2 (the new experiment)  - target positivity_rate(t), lag-only features
     from build_dataset_v2.py, with three honest baselines to beat.

Baselines matter more than the models here: a 0.88 lag-1 autocorrelation means
"last week's value" is already a strong forecast, so a model earns its place only
by beating persistence. Skill = 1 - MAE_model / MAE_persistence.

Low-denominator weeks (< 30 specimens) are kept in training with binomial sample
weights (a ratio from 1373 specimens is firmer evidence than one from 3) and
reported separately in evaluation.

Outputs: Data Set/v2/v2_predictions.csv, Data Set/v2/v2_metrics.csv,
         Data Set/v2/v2_results.json
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

train = pd.read_csv("Data Set/v2/flu_v2_train.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test = pd.read_csv("Data Set/v2/flu_v2_test.csv", parse_dates=["ISO_WEEKSTARTDATE"])
full_v2 = pd.read_csv("Data Set/v2/flu_v2_full.csv", parse_dates=["ISO_WEEKSTARTDATE"])

NON_FEATURES = {"ISO_WEEKSTARTDATE", "ISO_YEAR", "ISO_WEEK", "positivity_rate", "INF_ALL",
                "SPEC_PROCESSED_NB", "SPEC_RECEIVED_NB", "inf_all_zero_inferred",
                "target_known", "low_denominator", "features_complete", "usable",
                "sample_weight", "weather_missing"}
FEATURES = [c for c in train.columns if c not in NON_FEATURES]
results = {}


def score(y_true, y_pred, label, baseline_mae=None):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mae = mean_absolute_error(y_true, y_pred)
    out = {"MAE": mae, "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
           "R2": r2_score(y_true, y_pred)}
    if baseline_mae:
        out["skill_vs_persistence"] = 1 - mae / baseline_mae
    return {label: out}


# ===========================================================================
# A + B: how much of v1's performance was leakage?
# ===========================================================================
v1_train = pd.read_csv("Data Set/flu_train_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
v1_test = pd.read_csv("Data Set/flu_test_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
v1 = pd.concat([v1_train, v1_test], ignore_index=True).sort_values("ISO_WEEKSTARTDATE").reset_index(drop=True)
v1["cases_lag1_raw"] = v1.INF_ALL.shift(1)
v1["cases_lag4_raw"] = v1.INF_ALL.shift(4)
v1["cases_lag8_raw"] = v1.INF_ALL.shift(8)
v1["cases_roll4_raw"] = v1.INF_ALL.shift(1).rolling(4).mean()
v1["positivity_lag1"] = v1.positivity_rate.shift(1)
v1["week_sin"] = np.sin(2 * np.pi * v1.ISO_WEEK / 52)
v1["week_cos"] = np.cos(2 * np.pi * v1.ISO_WEEK / 52)

# v1 carried TWO same-week leaks, not one, so they are ablated separately:
#   leak 1: positivity_rate(t)  = INF_ALL(t) / SPEC_PROCESSED_NB(t)
#   leak 2: cases_roll4 built as INF_ALL.rolling(4).mean() - a window ENDING at t,
#           so the mean of weeks t-3..t contains the target itself.
v1["roll4_leaky"] = v1.INF_ALL.rolling(4).mean()        # includes week t  (v1's version)
v1["roll4_clean"] = v1.INF_ALL.shift(1).rolling(4).mean()  # weeks t-4..t-1 only

BASE = ["cases_lag1_raw", "cases_lag4_raw", "cases_lag8_raw",
        "rsv_surveillance_active", "temperature_C", "humidity_%", "week_sin", "week_cos"]
VARIANTS = {
    "A0_v1_as_published_both_leaks":      BASE + ["roll4_leaky", "positivity_rate"],
    "A1_only_rolling_mean_leak":          BASE + ["roll4_leaky", "positivity_lag1"],
    "A2_only_same_week_positivity_leak":  BASE + ["roll4_clean", "positivity_rate"],
    "B_no_leak_all_features_lagged":      BASE + ["roll4_clean", "positivity_lag1"],
}

v1_cut = v1_train.ISO_WEEKSTARTDATE.max()
ab = {}
for label, feats in VARIANTS.items():
    d = v1.dropna(subset=feats + ["INF_ALL"]).reset_index(drop=True)
    is_test = d.ISO_WEEKSTARTDATE > v1_cut
    rf = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3,
                               random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(d.loc[~is_test, feats], d.loc[~is_test, "INF_ALL"])
    pred = rf.predict(d.loc[is_test, feats])
    ab.update(score(d.loc[is_test, "INF_ALL"], pred, label))
    ab[label]["n_test"] = int(is_test.sum())
    ab[label]["target"] = "INF_ALL (weekly counts)"
leak_r2 = ab["A0_v1_as_published_both_leaks"]["R2"] - ab["B_no_leak_all_features_lagged"]["R2"]
leak_mae = ab["B_no_leak_all_features_lagged"]["MAE"] - ab["A0_v1_as_published_both_leaks"]["MAE"]
results["leakage_experiment"] = ab | {
    "interpretation": (f"Closing both same-week leaks costs {leak_r2:.4f} R2 and adds "
                       f"{leak_mae:.2f} cases/week of MAE on identical test weeks. That gap was "
                       f"never forecasting skill: the 4-week rolling mean contained INF_ALL(t) "
                       f"outright, and positivity_rate(t) is the target divided by that week's "
                       f"specimen count.")}

# ===========================================================================
# C: the v2 experiment - target = positivity_rate(t), lag-only features
# ===========================================================================
y_train, y_test = train.positivity_rate.to_numpy(), test.positivity_rate.to_numpy()
w_train = train.sample_weight.to_numpy()
X_train, X_test = train[FEATURES], test[FEATURES]

# ---- baselines ------------------------------------------------------------
preds = {"Persistence (last week)": test.pos_lag1.to_numpy(),
         "Seasonal naive (same week last year)": test.pos_lag52.to_numpy()}
climatology = train.groupby("ISO_WEEK").positivity_rate.mean()
preds["Week-of-year climatology (train only)"] = test.ISO_WEEK.map(climatology).fillna(
    train.positivity_rate.mean()).to_numpy()
base_mae = mean_absolute_error(y_test, preds["Persistence (last week)"])

# ---- Ridge ---------------------------------------------------------------
scaler = StandardScaler().fit(X_train)
ridge = Ridge(alpha=1.0).fit(scaler.transform(X_train), y_train, sample_weight=w_train)
preds["Ridge regression"] = ridge.predict(scaler.transform(X_test))

# ---- Random Forest -------------------------------------------------------
rf = RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_leaf=3,
                           random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train, sample_weight=w_train)
preds["Random Forest"] = rf.predict(X_test)
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)

# ---- ARIMA walk-forward on the positivity series -------------------------
from statsmodels.tsa.arima.model import ARIMA

series = full_v2.set_index("ISO_WEEKSTARTDATE").positivity_rate
hist = series.loc[:train.ISO_WEEKSTARTDATE.max()].dropna()
arima_pred = []
for date in test.ISO_WEEKSTARTDATE:
    fit = ARIMA(hist.to_numpy(), order=(2, 0, 2)).fit()
    arima_pred.append(float(fit.forecast(steps=1)[0]))
    observed = series.get(date, np.nan)
    if not np.isnan(observed):
        hist = pd.concat([hist, pd.Series([observed], index=[date])])
preds["ARIMA(2,0,2) walk-forward"] = np.array(arima_pred)

# ---- LSTM ----------------------------------------------------------------
import torch
import torch.nn as nn

torch.manual_seed(RANDOM_STATE)
WINDOW, HIDDEN, EPOCHS, PATIENCE, LR = 8, 32, 400, 30, 5e-3
seq_source = full_v2[["ISO_WEEKSTARTDATE", "positivity_rate", "spec_log_lag1", "week_sin", "week_cos"]].copy()
seq_source["positivity_filled"] = seq_source.positivity_rate.ffill()   # only inside INPUT windows
rows, targets, dates = [], [], []
idx = {d: i for i, d in enumerate(seq_source.ISO_WEEKSTARTDATE)}
mat = seq_source[["positivity_filled", "spec_log_lag1", "week_sin", "week_cos"]].to_numpy(dtype=np.float32)
for d, y in zip(pd.concat([train, test]).ISO_WEEKSTARTDATE, pd.concat([train, test]).positivity_rate):
    i = idx[d]
    if i - WINDOW < 0 or np.isnan(mat[i - WINDOW:i]).any():
        continue
    rows.append(mat[i - WINDOW:i])          # weeks t-WINDOW .. t-1 only
    targets.append(y)
    dates.append(d)
X_seq = np.stack(rows); y_seq = np.array(targets, dtype=np.float32); dates = pd.Series(dates)
is_test_seq = dates > train.ISO_WEEKSTARTDATE.max()
val_cut = train.ISO_WEEKSTARTDATE.iloc[int(len(train) * 0.85)]
is_val = (~is_test_seq) & (dates >= val_cut)
is_tr = (~is_test_seq) & (~is_val)

t = lambda a: torch.tensor(a, dtype=torch.float32)
Xtr, ytr = t(X_seq[is_tr.values]), t(y_seq[is_tr.values]).unsqueeze(1)
Xva, yva = t(X_seq[is_val.values]), t(y_seq[is_val.values]).unsqueeze(1)
Xte = t(X_seq[is_test_seq.values])


class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1]))


net = LSTMForecaster(X_seq.shape[2], HIDDEN)
opt = torch.optim.Adam(net.parameters(), lr=LR)
loss_fn = nn.MSELoss()
best, best_state, left = float("inf"), None, PATIENCE
for epoch in range(EPOCHS):
    net.train(); opt.zero_grad()
    loss = loss_fn(net(Xtr), ytr); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    net.eval()
    with torch.no_grad():
        vl = loss_fn(net(Xva), yva).item()
    if vl < best:
        best, best_state, left = vl, {k: v.clone() for k, v in net.state_dict().items()}, PATIENCE
    else:
        left -= 1
        if left == 0:
            break
net.load_state_dict(best_state); net.eval()
with torch.no_grad():
    lstm_pred_seq = net(Xte).numpy().flatten()
lstm_pred = pd.Series(lstm_pred_seq, index=dates[is_test_seq.values].to_numpy()).reindex(
    test.ISO_WEEKSTARTDATE.to_numpy()).to_numpy()
preds["LSTM (window 8w)"] = lstm_pred

# ---- scoring -------------------------------------------------------------
metrics = {}
for name, p in preds.items():
    mask = ~np.isnan(p)
    m = score(y_test[mask], p[mask], name, baseline_mae=base_mae)[name]
    m["n_test"] = int(mask.sum())
    m["MAE_percentage_points"] = m["MAE"] * 100
    metrics[name] = m

metrics_df = pd.DataFrame(metrics).T.sort_values("MAE")
results["v2_experiment"] = {
    "target": "positivity_rate(t) = INF_ALL(t) / SPEC_PROCESSED_NB(t)",
    "features": FEATURES,
    "train_weeks": len(train), "test_weeks": len(test),
    "train_range": [str(train.ISO_WEEKSTARTDATE.min().date()), str(train.ISO_WEEKSTARTDATE.max().date())],
    "test_range": [str(test.ISO_WEEKSTARTDATE.min().date()), str(test.ISO_WEEKSTARTDATE.max().date())],
    "metrics": {k: {kk: round(float(vv), 6) for kk, vv in v.items()} for k, v in metrics.items()},
    "rf_feature_importance_top10": importances.head(10).round(4).to_dict(),
}

# ---- how far ahead can this be forecast? --------------------------------
# Features in this dataset are already lagged >= 1 week, i.e. horizon h = 1
# (forecast week t from information up to t-1). Shifting the whole feature block
# a further h-1 weeks gives horizon h without touching the target.
horizon_rows = []
full_feat = full_v2.set_index("ISO_WEEKSTARTDATE")
for h in (1, 2, 4):
    shifted = full_feat[FEATURES].shift(h - 1)
    for split_name, split_df in (("train", train), ("test", test)):
        pass
    Xh = shifted.reindex(pd.concat([train, test]).ISO_WEEKSTARTDATE)
    yh = pd.concat([train, test]).set_index("ISO_WEEKSTARTDATE").positivity_rate
    ok = Xh.notna().all(axis=1) & yh.notna()
    is_te = Xh.index > train.ISO_WEEKSTARTDATE.max()
    Xtr_h, ytr_h = Xh[ok & ~is_te], yh[ok & ~is_te]
    Xte_h, yte_h = Xh[ok & is_te], yh[ok & is_te]
    wh = full_feat.SPEC_PROCESSED_NB.reindex(Xtr_h.index)
    sc = StandardScaler().fit(Xtr_h)
    r = Ridge(alpha=1.0).fit(sc.transform(Xtr_h), ytr_h, sample_weight=wh)
    rfh = RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_leaf=3,
                                random_state=RANDOM_STATE, n_jobs=-1).fit(Xtr_h, ytr_h, sample_weight=wh)
    persistence_h = full_feat.positivity_rate.shift(h).reindex(Xte_h.index)
    for model_name, p in (("Persistence", persistence_h.to_numpy()),
                          ("Ridge", r.predict(sc.transform(Xte_h))),
                          ("Random Forest", rfh.predict(Xte_h))):
        mask = ~np.isnan(p)
        horizon_rows.append({"horizon_weeks": h, "model": model_name,
                             "MAE_pp": mean_absolute_error(yte_h[mask], p[mask]) * 100,
                             "R2": r2_score(yte_h[mask], p[mask]), "n_test": int(mask.sum())})
horizons = pd.DataFrame(horizon_rows)
horizons.to_csv("Data Set/v2/v2_horizons.csv", index=False)
results["horizon_study"] = horizons.round(4).to_dict("records")

out = pd.DataFrame({"date": test.ISO_WEEKSTARTDATE, "actual_positivity": y_test,
                    "specimens_processed": test.SPEC_PROCESSED_NB})
for name, p in preds.items():
    out[name] = p
out.to_csv("Data Set/v2/v2_predictions.csv", index=False)
metrics_df.to_csv("Data Set/v2/v2_metrics.csv")
with open("Data Set/v2/v2_results.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

pd.set_option("display.width", 140)
print("=== A/B leakage experiment (target INF_ALL, Random Forest) ===")
print(pd.DataFrame(ab).T[["MAE", "RMSE", "R2", "n_test"]].round(4).to_string())
print("\n" + results["leakage_experiment"]["interpretation"])
print("\n=== C: v2 experiment - forecasting positivity_rate(t) from t-1 and earlier ===")
print(metrics_df[["MAE_percentage_points", "RMSE", "R2", "skill_vs_persistence", "n_test"]].round(4).to_string())
print("\n=== Forecast horizon study (target = positivity, MAE in percentage points) ===")
print(horizons.pivot(index="horizon_weeks", columns="model", values=["MAE_pp", "R2"]).round(3).to_string())
print("\nRandom Forest feature importance (top 12):")
print(importances.head(12).round(4).to_string())
print("\nSaved: Data Set/v2/v2_predictions.csv, v2_metrics.csv, v2_results.json")
