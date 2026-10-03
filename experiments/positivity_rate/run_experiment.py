"""Positivity-rate forecasting experiment on dataset v2.

Run from the repo root (after build_dataset_v2.py):
    python experiments/positivity_rate/run_experiment.py

Task: at the end of week t, forecast positivity_rate of week t+h (h = 1, 2, 4).
Only information observed up to week t is used as a feature, so nothing from the
target week (its INF_ALL, INF_A, INF_B, INF_NEGATIVE or SPEC_PROCESSED_NB) can
leak in. INF_A / INF_B come back only as *lagged composition* (share of A among
last week's positives), never as same-week counts.

Evaluation: rolling origin. For every forecast origin t in the test window the
model is trained only on rows whose target week is <= t (refit every
REFIT_EVERY weeks). Rows whose target week is not valid (missing week, unknown,
< 10 specimens) are dropped from training and from scoring; feature-side gaps
stay NaN and are handled inside the model (HistGradientBoosting natively, Ridge
via mean-imputation + missing indicator fitted on the training fold only).

Outputs (experiments/positivity_rate/results/):
    metrics.csv, predictions.csv, forecast_h1.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data Set" / "v2" / "flu_weekly_v2.csv"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
HORIZONS = [1, 2, 4]
TEST_START = pd.Timestamp("2024-01-01")  # 2.5 seasons held out, none used for tuning
REFIT_EVERY = 4
COVID = (pd.Timestamp("2020-03-09"), pd.Timestamp("2021-06-28"))  # lockdown/NPI period

df = pd.read_csv(DATA, parse_dates=["ISO_WEEKSTARTDATE"]).set_index("ISO_WEEKSTARTDATE")
y_obs = df["positivity_rate"].where(df["target_valid"] == 1)  # NaN = not a usable observation

# ---------------- features at origin t (all from weeks <= t) ----------------
F = pd.DataFrame(index=df.index)
for k in range(4):
    F[f"pos_lag{k}"] = y_obs.shift(k)  # lag0 = week t itself (known at origin)
F["pos_roll4"] = y_obs.rolling(4, min_periods=2).mean()
F["pos_diff1"] = y_obs - y_obs.shift(1)
F["obs_missing"] = y_obs.isna().astype(int)
F["share_A_lag0"] = df["share_A"]
F["share_A_roll4"] = df["share_A"].rolling(4, min_periods=1).mean()
F["log_tests_lag0"] = df["log_tests"]
F["tests_growth"] = df["log_tests"] - df["log_tests"].shift(1)
F["temp_anom"] = df["temp_anom"]
F["hum_anom"] = df["hum_anom"]
F["temp_anom_roll4"] = df["temp_anom"].rolling(4, min_periods=1).mean()
F["hum_anom_roll4"] = df["hum_anom"].rolling(4, min_periods=1).mean()
F["covid"] = ((df.index >= COVID[0]) & (df.index <= COVID[1])).astype(int)

FEATURE_SETS = {
    "F1_positivity_lags": ["pos_lag0", "pos_lag1", "pos_lag2", "pos_lag3", "pos_roll4", "pos_diff1", "obs_missing", "covid"],
}
FEATURE_SETS["F2_+composition_tests"] = FEATURE_SETS["F1_positivity_lags"] + ["share_A_lag0", "share_A_roll4", "log_tests_lag0", "tests_growth"]
FEATURE_SETS["F3_+weather"] = FEATURE_SETS["F2_+composition_tests"] + ["temp_anom", "hum_anom", "temp_anom_roll4", "hum_anom_roll4"]
SEASONAL = ["woy_sin", "woy_cos"]  # week-of-year of the TARGET week (calendar, known in advance)


def make_models():
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="mean", add_indicator=True, keep_empty_features=True),
                               StandardScaler(), Ridge(alpha=1.0)),
        "HistGBM": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                                 min_samples_leaf=10, l2_regularization=1.0, random_state=42),
    }


def frame_for(h):
    """Rows = origins t; target = y(t+h); target date = t + h weeks."""
    X = F.copy()
    tdate = X.index + pd.Timedelta(weeks=h)
    woy = pd.Index(tdate).isocalendar().week.to_numpy()
    X["woy_sin"], X["woy_cos"] = np.sin(2 * np.pi * woy / 52.18), np.cos(2 * np.pi * woy / 52.18)
    X["target"] = y_obs.shift(-h)
    X["target_date"] = tdate
    return X


rows, preds = [], []
for h in HORIZONS:
    X = frame_for(h)
    origins = X.index[(X["target_date"] >= TEST_START) & X["target"].notna()]
    # Climatology baseline: mean positivity for that ISO week in training years
    for fs_name, cols in [("baseline", None)] + list(FEATURE_SETS.items()):
        for exclude_covid in ([False] if fs_name == "baseline" else [False, True]):
            model_names = ["persistence", "seasonal_naive", "climatology"] if fs_name == "baseline" else list(make_models())
            for mname in model_names:
                out = []
                fitted = None
                for i, t in enumerate(origins):
                    xt = X.loc[t]
                    if mname == "persistence":
                        p = xt["pos_lag0"] if pd.notna(xt["pos_lag0"]) else xt["pos_roll4"]
                    elif mname == "seasonal_naive":
                        p = y_obs.get(xt["target_date"] - pd.Timedelta(weeks=52), np.nan)
                    elif mname == "climatology":
                        hist = y_obs[(y_obs.index <= t)].dropna()
                        hist = hist[hist.index.isocalendar().week == xt["target_date"].isocalendar()[1]]
                        p = hist.mean()
                    else:
                        if fitted is None or i % REFIT_EVERY == 0:
                            tr = X[(X["target_date"] <= t) & X["target"].notna()]
                            if exclude_covid:
                                tr = tr[~((tr["target_date"] >= COVID[0]) & (tr["target_date"] <= COVID[1]))]
                            fc = cols + SEASONAL
                            fitted = make_models()[mname].fit(tr[fc], tr["target"])
                        p = float(fitted.predict(X.loc[[t], cols + SEASONAL])[0])
                    out.append((t, xt["target_date"], xt["target"], p))
                o = pd.DataFrame(out, columns=["origin", "target_date", "actual", "pred"]).dropna()
                o["pred"] = o["pred"].clip(0, 1)
                err = o["pred"] - o["actual"]
                peak = o["actual"] >= o["actual"].quantile(0.75)
                rows.append({"h": h, "features": fs_name, "model": mname, "train_excl_covid": exclude_covid,
                             "n": len(o), "MAE_pp": 100 * err.abs().mean(), "RMSE_pp": 100 * np.sqrt((err ** 2).mean()),
                             "MAE_top25pct_weeks_pp": 100 * err[peak].abs().mean()})
                o[["h", "features", "model", "train_excl_covid"]] = h, fs_name, mname, exclude_covid
                preds.append(o)

m = pd.DataFrame(rows)
pers = m[m["model"] == "persistence"].set_index("h")["MAE_pp"]
m["skill_vs_persistence"] = 1 - m["MAE_pp"] / m["h"].map(pers)
m = m.round(3).sort_values(["h", "MAE_pp"])
m.to_csv(OUT / "metrics.csv", index=False)
P = pd.concat(preds)
P.to_csv(OUT / "predictions.csv", index=False)

# ---------------- leakage demonstration (what NOT to do) ----------------
# Same-week INF_A + INF_B + SPEC_PROCESSED_NB reconstruct the target exactly.
v = df[df["target_valid"] == 1]
leak = (v["INF_A"] + v["INF_B"]) / v["SPEC_PROCESSED_NB"]
print(f"Leakage demo: same-week (INF_A+INF_B)/SPEC_PROCESSED_NB reproduces positivity_rate "
      f"with max abs error {float((leak - v['positivity_rate']).abs().max()):.2e}")

pd.set_option("display.width", 200)
print(m.to_string(index=False))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    best = m[(m["h"] == 1) & ~m["features"].eq("baseline")].iloc[0]
    sel = P[(P["h"] == 1) & (P["features"] == best["features"]) & (P["model"] == best["model"])
            & (P["train_excl_covid"] == best["train_excl_covid"])]
    pe = P[(P["h"] == 1) & (P["model"] == "persistence")]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(sel["target_date"], 100 * sel["actual"], color="#222", lw=1.6, label="actual")
    ax.plot(sel["target_date"], 100 * sel["pred"], color="#1f77b4", lw=1.4, label=f"{best['model']} {best['features']}")
    ax.plot(pe["target_date"], 100 * pe["pred"], color="#999", lw=1, ls="--", label="persistence")
    ax.set_ylabel("positivity rate (%)"); ax.set_title("1-week-ahead positivity forecast, rolling origin (test 2024+)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "forecast_h1.png", dpi=130)
except ImportError:
    pass
