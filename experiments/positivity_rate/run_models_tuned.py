"""Improved versions of the six models, chosen on a validation window only.

Run from the repo root (after build_dataset_v2.py):
    python experiments/positivity_rate/run_models_tuned.py

Why a validation window: trying ideas and keeping whatever scores best on the
2024+ test weeks would tune the models to the test set and inflate the numbers.
So every choice below is made on 2022-2023 (VAL_START <= target week <
TEST_START), with the same rolling-origin protocol, and only the chosen setup
per model and horizon is reported on the test window, once.

Candidate improvements, per model and horizon:
  * features: F1 (positivity lags), F2 (+ share of A, test volume), F3 (+ weather)
  * target:   level y(t+h), or change y(t+h) - y(t) added back onto y(t)
              (anchors every model on persistence; trees cannot extrapolate a level)
  * weights:  none, or min(n, 300) / 300 with n = specimens tested in the target
              week (a positivity rate from 20 tests is noisier than from 2000)
  * ensemble: which members and how they are weighted; weights at origin t use
              only forecasts whose target week is already observed at t

Leakage rules are unchanged: features from features.py, training rows from
features.train_rows, every statistic fitted inside the fold.

Outputs (experiments/positivity_rate/results/models_tuned/):
  validation.csv  every candidate's score on 2022-2023
  metrics.csv     the chosen setup per model, scored on the 2024+ test window
  predictions.csv, forecasts.png
"""
import sys
import warnings
from itertools import product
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
from config import HORIZONS, REFIT_EVERY, TEST_START, VAL_START  # noqa: E402
from features import FEATURE_SETS, SEASONAL, build_features, frame_for, load_v2, train_rows  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "models_tuned"
OUT.mkdir(parents=True, exist_ok=True)
ENSEMBLE_WINDOW, ENSEMBLE_MIN = 26, 8
FS_SHORT = {"F1": "F1_positivity_lags", "F2": "F2_+composition_tests", "F3": "F3_+weather"}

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
                                          RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3,
                                                                max_features=0.5, random_state=42, n_jobs=-1)),
}
STEP = {"Ridge": "ridge", "ElasticNet": "elasticnet", "RandomForest": "randomforestregressor"}


class SarimaxForecaster:
    """Same SARIMAX as run_models.py: ARIMA(2,0,1)+const with K=2 Fourier week-of-year terms."""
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


def run_sklearn(X, origins, name, fs, target, weighted):
    cols = FEATURE_SETS[FS_SHORT[fs]] + SEASONAL
    out, fitted = [], None
    for i, t in enumerate(origins):
        if fitted is None or i % REFIT_EVERY == 0:
            tr = train_rows(X, t)
            yy = tr["target"] - tr["anchor"] if target == "delta" else tr["target"]
            keep = yy.notna()
            tr, yy = tr[keep], yy[keep]
            kw = {}
            if weighted:
                w = (tr["n_target"].clip(upper=300) / 300).to_numpy()
                kw = {f"{STEP[name]}__sample_weight": w} if name in STEP else {"sample_weight": w}
            fitted = SKLEARN[name]().fit(tr[cols], yy, **kw)
        p = float(fitted.predict(X.loc[[t], cols])[0])
        out.append(p + X.loc[t, "anchor"] if target == "delta" else p)
    return np.array(out)


def mae(pred, actual):
    return 100 * np.nanmean(np.abs(np.clip(pred, 0, 1) - actual))


def score(o):
    err = o["pred"] - o["actual"]
    peak = o["actual"] >= o["actual"].quantile(0.75)
    return {"n": len(o), "MAE_pp": 100 * err.abs().mean(), "RMSE_pp": 100 * np.sqrt((err ** 2).mean()),
            "MAE_top25pct_weeks_pp": 100 * err[peak].abs().mean()}


def ensemble(P, members, origins, how):
    out = []
    for t in origins:
        cur = P.loc[t, members].to_numpy(dtype=float)
        seen = P[P["target_date"] <= t].tail(ENSEMBLE_WINDOW)
        if how == "median":
            out.append(float(np.median(cur))); continue
        err = seen[members].sub(seen["actual"], axis=0).abs().mean().to_numpy() if len(seen) >= ENSEMBLE_MIN else None
        if err is None:
            out.append(float(cur.mean())); continue
        if how == "top3":
            top = np.argsort(err)[:3]
            out.append(float(cur[top].mean()))
        else:  # inverse trailing MAE
            w = 1 / (err + 1e-4)
            out.append(float(np.dot(w / w.sum(), cur)))
    return np.array(out)


val_rows, rows, preds = [], [], []
for h in HORIZONS:
    X = frame_for(F, y_obs, h)
    X["anchor"] = X["pos_lag0"].fillna(X["pos_roll4"])              # persistence forecast, observed at t
    X["n_target"] = df["SPEC_PROCESSED_NB"].shift(-h)                # training weight only, never a feature
    origins = X.index[(X["target_date"] >= VAL_START) & X["target"].notna()]
    P = pd.DataFrame({"target_date": X.loc[origins, "target_date"], "actual": X.loc[origins, "target"]})
    is_val = (P["target_date"] < TEST_START).to_numpy()
    is_test = ~is_val

    P["Persistence"] = X.loc[origins, "anchor"]
    sx = SarimaxForecaster()
    P["SARIMAX"] = [sx.predict(t, h) for t in origins]
    for col in ("Persistence", "SARIMAX"):
        val_rows.append({"h": h, "model": col, "setup": "-", "val_MAE_pp": mae(P[col][is_val], P["actual"][is_val])})

    chosen = {}
    for name in SKLEARN:
        best = None
        for fs, target, weighted in product(("F1", "F2", "F3"), ("level", "delta"), (False, True)):
            setup = f"{fs}|{target}|{'weighted' if weighted else 'unweighted'}"
            p = run_sklearn(X, origins, name, fs, target, weighted)
            v = mae(p[is_val], P["actual"][is_val])
            val_rows.append({"h": h, "model": name, "setup": setup, "val_MAE_pp": v})
            print(f"h={h} {name:12s} {setup:24s} val MAE={v:.3f}", flush=True)
            if best is None or v < best[0]:
                best = (v, setup, p)
        chosen[name] = best[1]
        P[name] = best[2]

    members_all = ["Persistence", "SARIMAX", *SKLEARN]
    P[members_all] = P[members_all].clip(0, 1)
    best = None
    for mem_name, members in (("Ridge+LightGBM+Persistence", ["Ridge", "LightGBM", "Persistence"]),
                              ("all six", members_all)):
        for how in ("inverse_MAE", "top3", "median"):
            if how == "top3" and len(members) <= 3:
                continue
            p = ensemble(P, members, origins, how)
            v = mae(p[is_val], P["actual"][is_val])
            setup = f"{mem_name}|{how}"
            val_rows.append({"h": h, "model": "Ensemble", "setup": setup, "val_MAE_pp": v})
            print(f"h={h} Ensemble     {setup:36s} val MAE={v:.3f}", flush=True)
            if best is None or v < best[0]:
                best = (v, setup, p)
    chosen["Ensemble"] = best[1]
    P["Ensemble"] = best[2]

    for name in ["Persistence", "Ridge", "ElasticNet", "SARIMAX", "LightGBM", "RandomForest", "Ensemble"]:
        o = P.loc[is_test, ["target_date", "actual"]].assign(pred=P.loc[is_test, name].clip(0, 1)).dropna()
        rows.append({"h": h, "model": name, "setup": chosen.get(name, "-"), **score(o)})
        preds.append(o.assign(h=h, model=name).rename_axis("origin").reset_index())

pd.DataFrame(val_rows).round(3).to_csv(OUT / "validation.csv", index=False)
m = pd.DataFrame(rows)
base = m[m["model"] == "Persistence"].set_index("h")
m["skill_MAE_vs_persistence"] = 1 - m["MAE_pp"] / m["h"].map(base["MAE_pp"])
m["skill_RMSE_vs_persistence"] = 1 - m["RMSE_pp"] / m["h"].map(base["RMSE_pp"])
m = m.round(3).sort_values(["h", "MAE_pp"])
m.to_csv(OUT / "metrics.csv", index=False)
P_all = pd.concat(preds)
P_all.to_csv(OUT / "predictions.csv", index=False)
pd.set_option("display.width", 220)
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
