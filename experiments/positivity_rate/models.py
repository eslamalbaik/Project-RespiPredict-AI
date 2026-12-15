"""Forecasters and the rolling-origin runner shared by every v3 script.

Every statistic a model learns (imputation means, scaling, ARIMA parameters,
LSTM normalisation, early-stopping split) is computed inside the training
fold of the origin it forecasts from: train_rows(X, t) holds only rows whose
target week is <= t.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import REFIT_EVERY
from features import SEASONAL, train_rows


def make_sklearn(name, params):
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="mean", add_indicator=True, keep_empty_features=True),
                             StandardScaler(), Ridge(alpha=params["alpha"]))
    return HistGradientBoostingRegressor(max_iter=300, min_samples_leaf=10, l2_regularization=1.0,
                                         random_state=42, **params)


# ---------------------------------------------------------------- ARIMA
class ArimaForecaster:
    """ARIMA(2,0,1)+const on the positivity series itself (NaN = missing, handled by
    the Kalman filter, no imputation). Parameters refit on data <= t every REFIT
    origins; between refits the fitted parameters are re-filtered on data <= origin."""
    REFIT = 13

    def __init__(self, y_obs):
        self.y_obs, self.res, self.n = y_obs, None, 0

    def predict(self, t, h):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        hist = (100 * self.y_obs[self.y_obs.index <= t]).asfreq("7D")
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
    """Architecture (as implemented):
        input   : window of the last WINDOW=8 weeks x k features (F2 set + 2 seasonal = 14)
        layer 1 : LSTM, 1 layer, `hidden` units (16 or 32, chosen on validation)
        layer 2 : Dropout(p=0.2) on the last hidden state
        output  : Linear(hidden -> 1) = positivity_rate(t+h) (x10 internally)
    Adam (lr 3e-3), MSE loss, full-batch, max 300 epochs, early stopping with
    patience 30 on the last 15% of the training fold (by target date), gradient
    clipping 1.0, ensemble mean over 3 seeds, refit every 13 origins.
    Normalisation stats come from the training fold only; NaN -> 0 after
    standardising (= fold mean), the obs_missing flag tells the model."""
    WINDOW, EPOCHS, PATIENCE, LR, SEEDS, REFIT = 8, 300, 30, 3e-3, (0, 1, 2), 13

    def __init__(self, X, cols, hidden=32):
        self.X, self.cols, self.hidden, self.models, self.n = X, cols, hidden, None, 0
        self.pos = {d: i for i, d in enumerate(X.index)}

    def _windows(self, M, origins):
        idx = np.array([self.pos[o] for o in origins])
        return np.stack([M[i - self.WINDOW + 1:i + 1] for i in idx]).astype(np.float32)

    def _fit(self, t):
        import torch
        import torch.nn as nn
        torch.set_num_threads(2)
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
            net = Net(len(self.cols), self.hidden)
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


# ---------------------------------------------------------------- runner
def run_config(X, y_obs, h, cand, origins, require_actual=True):
    """Rolling-origin forecasts of one candidate over `origins` (chronological).
    cand: dict(model, features, cols, excl_covid, params)."""
    mname, cols, excl, params = cand["model"], cand["cols"], cand["excl_covid"], cand["params"]
    stateful = (ArimaForecaster(y_obs) if mname == "ARIMA"
                else LstmForecaster(X, cols + SEASONAL, **params) if mname == "LSTM" else None)
    out, fitted = [], None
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
                fitted = make_sklearn(mname, params).fit(tr[cols + SEASONAL], tr["target"])
            p = float(fitted.predict(X.loc[[t], cols + SEASONAL])[0])
        out.append((t, xt["target_date"], xt["target"], p))
    o = pd.DataFrame(out, columns=["origin", "target_date", "actual", "pred"])
    o = o.dropna() if require_actual else o.dropna(subset=["pred"])
    o["pred"] = o["pred"].clip(0, 1)
    return o


def params_str(params):
    return ";".join(f"{k}={v}" for k, v in sorted(params.items())) if params else "-"


def candidates(feature_sets, ridge_alphas, hgb_grid, lstm_hidden, fast=False):
    yield dict(model="persistence", features="baseline", cols=None, excl_covid=False, params={})
    yield dict(model="seasonal_naive", features="baseline", cols=None, excl_covid=False, params={})
    yield dict(model="climatology", features="baseline", cols=None, excl_covid=False, params={})
    yield dict(model="ARIMA", features="target_only", cols=None, excl_covid=False, params={})
    for fs, cols in feature_sets.items():
        for excl in (False, True):
            for a in ridge_alphas:
                yield dict(model="Ridge", features=fs, cols=cols, excl_covid=excl, params={"alpha": a})
            for g in hgb_grid:
                yield dict(model="HistGBM", features=fs, cols=cols, excl_covid=excl, params=dict(g))
    if not fast:
        for hd in lstm_hidden:
            yield dict(model="LSTM", features="F2_+composition_tests", cols=feature_sets["F2_+composition_tests"],
                       excl_covid=False, params={"hidden": hd})


def score(o):
    err = o["pred"] - o["actual"]
    peak = o["actual"] >= o["actual"].quantile(0.75)
    return {"n": len(o), "MAE_pp": 100 * err.abs().mean(), "RMSE_pp": 100 * np.sqrt((err ** 2).mean()),
            "MAE_top25pct_weeks_pp": 100 * err[peak].abs().mean()}


BASELINES = {"persistence", "seasonal_naive", "climatology"}


def select_on_validation(mval):
    """Model selection uses ONLY validation-period metrics (mval). Returns, per
    horizon, the overall winner among learned models and the winner of each
    model family. Nothing from the test period is an input to this function."""
    learned = mval[~mval["model"].isin(BASELINES)]
    rows = []
    for h, g in learned.groupby("h"):
        best = g.sort_values(["MAE_pp", "RMSE_pp"]).iloc[0]
        rows.append({**best[["h", "model", "features", "train_excl_covid", "params"]].to_dict(), "role": "selected"})
        for fam, gf in g.groupby("model"):
            b = gf.sort_values(["MAE_pp", "RMSE_pp"]).iloc[0]
            rows.append({**b[["h", "model", "features", "train_excl_covid", "params"]].to_dict(), "role": f"best_{fam}"})
        for (fam, fs), gf in g.groupby(["model", "features"]):
            b = gf.sort_values(["MAE_pp", "RMSE_pp"]).iloc[0]
            rows.append({**b[["h", "model", "features", "train_excl_covid", "params"]].to_dict(), "role": f"best_{fam}|{fs}"})
    return pd.DataFrame(rows)
