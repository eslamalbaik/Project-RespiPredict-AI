"""Positivity-rate forecasting experiment on dataset v2.

Run from the repo root (after build_dataset_v2.py):
    python experiments/positivity_rate/run_experiment.py          # all models
    python experiments/positivity_rate/run_experiment.py --fast   # skip LSTM

Task: at the end of week t, forecast positivity_rate of week t+h (h = 1, 2, 4).
Only information observed up to week t is a feature (features.py); nothing
from the target week (its INF_ALL, INF_A, INF_B, INF_NEGATIVE or
SPEC_PROCESSED_NB) can leak in. INF_A / INF_B come back only as lagged
composition (share of A among this week's positives).

Evaluation: rolling origin. For every origin t in the test window, each model
is (re)fitted only on rows whose target week is <= t (features.train_rows).
Every statistic a model learns (imputation means, scaling, ARIMA parameters,
LSTM normalisation, early-stopping split) is computed inside that training
fold. Rows whose target week is not valid (missing week, unknown, < 10
specimens) are dropped from training and scoring; feature-side gaps stay NaN.

Hyperparameters are fixed up front and were never tuned on the test window.

Outputs (experiments/positivity_rate/results/): metrics.csv, predictions.csv, forecasts.png
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HORIZONS, REFIT_EVERY, TEST_START  # noqa: E402
from features import FEATURE_SETS, SEASONAL, build_features, frame_for, load_v2, train_rows  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
FAST = "--fast" in sys.argv

df = load_v2()
F, y_obs = build_features(df)


def make_sklearn(name):
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="mean", add_indicator=True, keep_empty_features=True),
                             StandardScaler(), Ridge(alpha=1.0))
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                         min_samples_leaf=10, l2_regularization=1.0, random_state=42)


# ---------------------------------------------------------------- ARIMA
class ArimaForecaster:
    """ARIMA(2,0,1)+const on the positivity series itself (NaN = missing, handled by
    the Kalman filter, no imputation). Parameters refit on data <= t; between
    refits the fitted parameters are re-filtered on data <= origin."""
    REFIT = 13

    def __init__(self):
        self.res = None
        self.n = 0

    def predict(self, t, h):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        hist = (100 * y_obs[y_obs.index <= t]).asfreq("7D")
        if self.res is None or self.n % self.REFIT == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.res = SARIMAX(hist, order=(2, 0, 1), trend="c").fit(disp=False)
            cur = self.res
        else:
            cur = self.res.apply(hist)
        self.n += 1
        return float(cur.forecast(h).iloc[-1]) / 100


# ---------------------------------------------------------------- LSTM
class LstmForecaster:
    """1-layer LSTM over the last WINDOW weeks of F2 features -> y(t+h).
    Normalisation stats come from the training fold only; NaN -> 0 after
    standardising (= fold mean), the obs_missing flag tells the model.
    Early stopping uses the last 15% of the fold by target date. 3 seeds averaged."""
    WINDOW, HIDDEN, EPOCHS, PATIENCE, LR, SEEDS, REFIT = 8, 32, 300, 30, 3e-3, (0, 1, 2), 13

    def __init__(self, X, cols):
        self.X, self.cols, self.models, self.n = X, cols, None, 0
        self.pos = {d: i for i, d in enumerate(X.index)}

    def _windows(self, M, origins):
        idx = np.array([self.pos[o] for o in origins])
        return np.stack([M[i - self.WINDOW + 1:i + 1] for i in idx]).astype(np.float32)

    def _fit(self, t):
        import torch
        import torch.nn as nn
        tr = train_rows(self.X, t)
        tr = tr[[self.pos[o] >= self.WINDOW - 1 for o in tr.index]]
        self.mu = tr[self.cols].mean()
        self.sd = tr[self.cols].std().replace(0, 1).fillna(1)
        self.M = ((self.X[self.cols] - self.mu) / self.sd).fillna(0).to_numpy()
        Xw = torch.tensor(self._windows(self.M, tr.index))
        yw = torch.tensor(10 * tr["target"].to_numpy(dtype=np.float32)).unsqueeze(1)
        n_val = max(1, int(0.15 * len(tr)))
        Xt, yt, Xv, yv = Xw[:-n_val], yw[:-n_val], Xw[-n_val:], yw[-n_val:]

        class Net(nn.Module):
            def __init__(s, k, hdim):
                super().__init__()
                s.lstm, s.drop, s.fc = nn.LSTM(k, hdim, batch_first=True), nn.Dropout(0.2), nn.Linear(hdim, 1)

            def forward(s, x):
                return s.fc(s.drop(s.lstm(x)[1][0][-1]))

        self.models = []
        for seed in self.SEEDS:
            torch.manual_seed(seed)
            net = Net(len(self.cols), self.HIDDEN)
            opt = torch.optim.Adam(net.parameters(), lr=self.LR)
            best, best_state, wait = np.inf, None, self.PATIENCE
            for _ in range(self.EPOCHS):
                net.train(); opt.zero_grad()
                loss = nn.functional.mse_loss(net(Xt), yt)
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                net.eval()
                with torch.no_grad():
                    v = nn.functional.mse_loss(net(Xv), yv).item()
                if v < best:
                    best, best_state, wait = v, {k: p.clone() for k, p in net.state_dict().items()}, self.PATIENCE
                else:
                    wait -= 1
                    if wait == 0:
                        break
            net.load_state_dict(best_state); net.eval()
            self.models.append(net)

    def predict(self, t, h):
        import torch
        if self.models is None or self.n % self.REFIT == 0:
            self._fit(t)
        self.n += 1
        x = torch.tensor(self._windows(self.M, [t]))
        with torch.no_grad():
            return float(np.mean([m(x).item() for m in self.models])) / 10


# ---------------------------------------------------------------- run
def configs():
    yield "baseline", None, False, "persistence"
    yield "baseline", None, False, "seasonal_naive"
    yield "baseline", None, False, "climatology"
    yield "target_only", None, False, "ARIMA"
    for fs, cols in FEATURE_SETS.items():
        for excl in (False, True):
            for m in ("Ridge", "HistGBM"):
                yield fs, cols, excl, m
    if not FAST:
        yield "F2_+composition_tests", FEATURE_SETS["F2_+composition_tests"], False, "LSTM"


rows, preds = [], []
for h in HORIZONS:
    X = frame_for(F, y_obs, h)
    origins = X.index[(X["target_date"] >= TEST_START) & X["target"].notna()]
    for fs_name, cols, excl, mname in configs():
        out, fitted = [], None
        stateful = ArimaForecaster() if mname == "ARIMA" else LstmForecaster(X, cols + SEASONAL) if mname == "LSTM" else None
        for i, t in enumerate(origins):
            xt = X.loc[t]
            if mname == "persistence":
                p = xt["pos_lag0"] if pd.notna(xt["pos_lag0"]) else xt["pos_roll4"]
            elif mname == "seasonal_naive":
                p = y_obs.get(xt["target_date"] - pd.Timedelta(weeks=52), np.nan)
            elif mname == "climatology":
                hist = y_obs[y_obs.index <= t].dropna()
                p = hist[hist.index.isocalendar().week == xt["target_date"].isocalendar()[1]].mean()
            elif stateful is not None:
                p = stateful.predict(t, h)
            else:
                if fitted is None or i % REFIT_EVERY == 0:
                    tr = train_rows(X, t, exclude_covid=excl)
                    fitted = make_sklearn(mname).fit(tr[cols + SEASONAL], tr["target"])
                p = float(fitted.predict(X.loc[[t], cols + SEASONAL])[0])
            out.append((t, xt["target_date"], xt["target"], p))
        o = pd.DataFrame(out, columns=["origin", "target_date", "actual", "pred"]).dropna()
        o["pred"] = o["pred"].clip(0, 1)
        err = o["pred"] - o["actual"]
        peak = o["actual"] >= o["actual"].quantile(0.75)
        rows.append({"h": h, "features": fs_name, "model": mname, "train_excl_covid": excl, "n": len(o),
                     "MAE_pp": 100 * err.abs().mean(), "RMSE_pp": 100 * np.sqrt((err ** 2).mean()),
                     "MAE_top25pct_weeks_pp": 100 * err[peak].abs().mean()})
        o[["h", "features", "model", "train_excl_covid"]] = h, fs_name, mname, excl
        preds.append(o)
        print(f"h={h} {mname:14s} {fs_name:22s} excl_covid={excl!s:5s} MAE={rows[-1]['MAE_pp']:.3f}pp", flush=True)

m = pd.DataFrame(rows)
pers = m[m["model"] == "persistence"].set_index("h")["MAE_pp"]
pers_rmse = m[m["model"] == "persistence"].set_index("h")["RMSE_pp"]
m["skill_MAE_vs_persistence"] = 1 - m["MAE_pp"] / m["h"].map(pers)
m["skill_RMSE_vs_persistence"] = 1 - m["RMSE_pp"] / m["h"].map(pers_rmse)
m = m.round(3).sort_values(["h", "MAE_pp"])
m.to_csv(OUT / "metrics.csv", index=False)
P = pd.concat(preds)
P.to_csv(OUT / "predictions.csv", index=False)

v = df[df["target_valid"] == 1]
leak = (v["INF_A"] + v["INF_B"]) / v["SPEC_PROCESSED_NB"]
print(f"\nLeakage demo: same-week (INF_A+INF_B)/SPEC_PROCESSED_NB reproduces positivity_rate "
      f"with max abs error {float((leak - v['positivity_rate']).abs().max()):.2e}")
pd.set_option("display.width", 220)
print(m.to_string(index=False))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, h in zip(axes, (1, 4)):
        best = m[(m["h"] == h) & ~m["features"].eq("baseline")].iloc[0]
        sel = P[(P["h"] == h) & (P["features"] == best["features"]) & (P["model"] == best["model"])
                & (P["train_excl_covid"] == best["train_excl_covid"])]
        pe = P[(P["h"] == h) & (P["model"] == "persistence")]
        ax.plot(sel["target_date"], 100 * sel["actual"], color="#222", lw=1.6, label="actual")
        ax.plot(sel["target_date"], 100 * sel["pred"], color="#1f77b4", lw=1.4, label=f"{best['model']} {best['features']}")
        ax.plot(pe["target_date"], 100 * pe["pred"], color="#999", lw=1, ls="--", label="persistence")
        ax.set_ylabel("positivity rate (%)"); ax.set_title(f"{h}-week-ahead forecast, rolling origin (test 2024+)")
        ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "forecasts.png", dpi=130)
except ImportError:
    pass
