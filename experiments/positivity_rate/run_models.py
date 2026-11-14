"""The six shortlisted models for RespiPredict, on dataset v2.

Run from the repo root (after build_dataset_v2.py):
    python experiments/positivity_rate/run_models.py

Models (all forecast positivity_rate(t+h) for h = 1, 2, 4 at the end of week t):
  1. Persistence      y(t+h) = y(t)  (the reference every model must beat)
  2. Ridge / ElasticNet  linear models on the F2 feature set
  3. SARIMAX          ARIMA(2,0,1) + Fourier week-of-year terms as exogenous input
  4. LightGBM         gradient-boosted trees on F2
  5. Random Forest    bagged trees on F2
  6. Ensemble         weighted mean of Ridge, LightGBM and Persistence; weights
                      are inverse trailing MAE on targets already observed at t

Same protocol as run_experiment.py: rolling origin over the 2024+ test window,
features only from features.py, training rows from features.train_rows (target
week <= origin), every statistic fitted inside the fold, hyperparameters fixed
up front and never tuned on the test window. The ensemble weights at origin t
use only forecasts whose target week is <= t, so they never see the future.

Outputs (experiments/positivity_rate/results/models/): metrics.csv, predictions.csv, forecasts.png
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HORIZONS, REFIT_EVERY, TEST_START  # noqa: E402
from features import FEATURE_SETS, SEASONAL, build_features, frame_for, load_v2, train_rows  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "models"
OUT.mkdir(parents=True, exist_ok=True)
COLS = FEATURE_SETS["F2_+composition_tests"] + SEASONAL
ENSEMBLE_OF = ("Ridge", "LightGBM", "Persistence")
ENSEMBLE_WINDOW, ENSEMBLE_MIN = 26, 8   # trailing weeks used for weights; equal weights until this many are observed

df = load_v2()
F, y_obs = build_features(df)


def linear(est):
    return make_pipeline(SimpleImputer(strategy="mean", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), est)


SKLEARN = {
    "Ridge": lambda: linear(Ridge(alpha=1.0)),
    "ElasticNet": lambda: linear(ElasticNet(alpha=0.0005, l1_ratio=0.5, max_iter=20000)),
    "LightGBM": lambda: LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=3,
                                      min_child_samples=10, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1),
    "RandomForest": lambda: make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                          RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=3,
                                                                max_features=0.5, random_state=42, n_jobs=-1)),
}


class SarimaxForecaster:
    """ARIMA(2,0,1)+const with K=2 Fourier week-of-year harmonics as exogenous
    regressors. The calendar is known in advance, so the future exog values are
    legitimate; the series itself is only used up to t (NaN handled by the Kalman
    filter). Parameters refit every REFIT origins, re-filtered on data <= t between refits."""
    REFIT, K = 13, 2

    def __init__(self):
        self.res, self.n = None, 0

    def _exog(self, idx):
        woy = pd.Index(idx).isocalendar().week.to_numpy()
        return pd.DataFrame({f"{f}{k}": fn(2 * np.pi * k * woy / 52.18)
                             for k in range(1, self.K + 1) for f, fn in (("sin", np.sin), ("cos", np.cos))},
                            index=idx)

    def predict(self, t, h):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        hist = (100 * y_obs[y_obs.index <= t]).asfreq("7D")
        ex = self._exog(hist.index)
        if self.res is None or self.n % self.REFIT == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.res = SARIMAX(hist, exog=ex, order=(2, 0, 1), trend="c").fit(disp=False)
            cur = self.res
        else:
            cur = self.res.apply(hist, exog=ex)
        self.n += 1
        fut = pd.date_range(hist.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="7D")
        return float(cur.forecast(h, exog=self._exog(fut)).iloc[-1]) / 100


def score(o):
    err = o["pred"] - o["actual"]
    peak = o["actual"] >= o["actual"].quantile(0.75)
    return {"n": len(o), "MAE_pp": 100 * err.abs().mean(), "RMSE_pp": 100 * np.sqrt((err ** 2).mean()),
            "MAE_top25pct_weeks_pp": 100 * err[peak].abs().mean()}


rows, preds = [], []
for h in HORIZONS:
    X = frame_for(F, y_obs, h)
    origins = X.index[(X["target_date"] >= TEST_START) & X["target"].notna()]
    P = pd.DataFrame({"target_date": X.loc[origins, "target_date"], "actual": X.loc[origins, "target"]})

    P["Persistence"] = X.loc[origins, "pos_lag0"].fillna(X.loc[origins, "pos_roll4"])
    for name, make in SKLEARN.items():
        out, fitted = [], None
        for i, t in enumerate(origins):
            if fitted is None or i % REFIT_EVERY == 0:
                tr = train_rows(X, t)
                fitted = make().fit(tr[COLS], tr["target"])
            out.append(float(fitted.predict(X.loc[[t], COLS])[0]))
        P[name] = out
    sx = SarimaxForecaster()
    P["SARIMAX"] = [sx.predict(t, h) for t in origins]
    members = list(ENSEMBLE_OF)
    P[members] = P[members].clip(0, 1)

    # Ensemble: weights from forecasts whose target week is already observed at origin t
    ens = []
    for t in origins:
        seen = P[P["target_date"] <= t].tail(ENSEMBLE_WINDOW)
        if len(seen) < ENSEMBLE_MIN:
            w = np.ones(len(members))
        else:
            w = 1 / (seen[members].sub(seen["actual"], axis=0).abs().mean().to_numpy() + 1e-4)
        ens.append(float(np.dot(w / w.sum(), P.loc[t, members].to_numpy(dtype=float))))
    P["Ensemble"] = ens

    for name in ["Persistence", "Ridge", "ElasticNet", "SARIMAX", "LightGBM", "RandomForest", "Ensemble"]:
        o = P[["target_date", "actual"]].assign(pred=P[name].clip(0, 1)).dropna()
        rows.append({"h": h, "model": name, **score(o)})
        preds.append(o.assign(h=h, model=name).rename_axis("origin").reset_index())
        print(f"h={h} {name:13s} MAE={rows[-1]['MAE_pp']:.3f}pp", flush=True)

m = pd.DataFrame(rows)
base = m[m["model"] == "Persistence"].set_index("h")
m["skill_MAE_vs_persistence"] = 1 - m["MAE_pp"] / m["h"].map(base["MAE_pp"])
m["skill_RMSE_vs_persistence"] = 1 - m["RMSE_pp"] / m["h"].map(base["RMSE_pp"])
m = m.round(3).sort_values(["h", "MAE_pp"])
m.to_csv(OUT / "metrics.csv", index=False)
P_all = pd.concat(preds)
P_all.to_csv(OUT / "predictions.csv", index=False)
pd.set_option("display.width", 200)
print(m.to_string(index=False))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(11, 3.4 * len(HORIZONS)), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        best = m[(m["h"] == h) & (m["model"] != "Persistence")].iloc[0]["model"]
        sel = P_all[P_all["h"] == h]
        a = sel[sel["model"] == "Persistence"]
        ax.plot(a["target_date"], 100 * a["actual"], color="#222", lw=1.6, label="actual")
        for name, style in ((best, dict(color="#1f77b4", lw=1.4)), ("Persistence", dict(color="#999", lw=1, ls="--"))):
            s = sel[sel["model"] == name]
            ax.plot(s["target_date"], 100 * s["pred"], label=name, **style)
        ax.set_ylabel("positivity rate (%)"); ax.set_title(f"{h}-week-ahead, rolling origin (test 2024+)")
        ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "forecasts.png", dpi=130)
except ImportError:
    pass
