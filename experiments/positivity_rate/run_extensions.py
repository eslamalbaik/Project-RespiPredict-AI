"""Follow-up experiments from the plan (section 9), all on the same leakage-safe
rolling-origin setup as run_experiment.py and scored on the same 133 test weeks.

Run from the repo root:
    python experiments/positivity_rate/run_extensions.py

A. Target transform: level vs change (y(t+h) - y(t)) vs logit.
B. Sample weights by specimen count, and using low-volume weeks as weighted targets.
C. 2022+ sub-model: subtype shares (H3, H1N1pdm09, B/Victoria) and RSV.
D. Prediction intervals: rolling split-conformal, absolute and level-scaled.

Base model everywhere: Ridge + F2 (best model of run_experiment.py).
Outputs: results/extensions_metrics.csv, results/intervals.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HORIZONS, REFIT_EVERY, TEST_START  # noqa: E402
from features import FEATURE_SETS, SEASONAL, build_features, frame_for, load_v2  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
SUB_START = pd.Timestamp("2022-06-06")   # first full week with every subtype column reported
EPS = 0.005                              # logit floor/ceiling for 0% / 100% weeks
W_CAP = 300                              # specimens at which a week gets full weight
F2 = FEATURE_SETS["F2_+composition_tests"]
F4 = FEATURE_SETS["F4_+subtypes_rsv_2022+"]

df = load_v2()
F, y_valid = build_features(df)
# Any week whose positivity is known (incl. < 10 specimens) - only used as an extra weighted target in B
y_known = df["positivity_rate"].where(df["inf_all_status"].isin(["reported", "implied_zero"]))
n_spec = df["SPEC_PROCESSED_NB"]


def ridge():
    return make_pipeline(SimpleImputer(strategy="mean", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), Ridge(alpha=1.0))


def rolling(h, cols, transform="level", weights=None, train_target=None, train_from=None, start=TEST_START):
    """Rolling-origin forecasts. Training rows: target week <= origin t (and >= train_from).
    Scoring rows: target week >= start with a valid target. Returns origin, target_date, actual, pred, lag0."""
    X = frame_for(F, y_valid, h)
    X["target_train"] = (train_target if train_target is not None else y_valid).shift(-h)
    X["w"] = n_spec.shift(-h).clip(upper=W_CAP) / W_CAP if weights else 1.0
    origins = X.index[(X["target_date"] >= start) & X["target"].notna()]
    out, fitted = [], None
    for i, t in enumerate(origins):
        if fitted is None or i % REFIT_EVERY == 0:
            tr = X[(X["target_date"] <= t) & X["target_train"].notna()]
            if train_from is not None:
                tr = tr[tr["target_date"] >= train_from]
            ytr = tr["target_train"]
            if transform == "delta":
                tr = tr[tr["pos_lag0"].notna()]; ytr = tr["target_train"] - tr["pos_lag0"]
            elif transform == "logit":
                ytr = logit(ytr.clip(EPS, 1 - EPS))
            fitted = ridge().fit(tr[cols + SEASONAL], ytr, ridge__sample_weight=tr["w"].to_numpy())
        xt = X.loc[[t], cols + SEASONAL]
        p = float(fitted.predict(xt)[0])
        base = X.at[t, "pos_lag0"] if pd.notna(X.at[t, "pos_lag0"]) else X.at[t, "pos_roll4"]
        if transform == "delta":
            p = base + p
        elif transform == "logit":
            p = float(expit(p))
        out.append((t, X.at[t, "target_date"], X.at[t, "target"], min(max(p, 0.0), 1.0), base))
    return pd.DataFrame(out, columns=["origin", "target_date", "actual", "pred", "lag0"])


def score(o):
    e = o["pred"] - o["actual"]
    peak = o["actual"] >= o["actual"].quantile(0.75)
    return {"n": len(o), "MAE_pp": 100 * e.abs().mean(), "RMSE_pp": 100 * np.sqrt((e ** 2).mean()),
            "MAE_top25pct_weeks_pp": 100 * e[peak].abs().mean()}


rows = []
for h in HORIZONS:
    X = frame_for(F, y_valid, h)
    test = X[(X["target_date"] >= TEST_START) & X["target"].notna()]
    pers = pd.DataFrame({"actual": test["target"], "pred": test["pos_lag0"].fillna(test["pos_roll4"])})
    rows.append({"h": h, "experiment": "reference", "variant": "persistence", **score(pers)})

    runs = {
        ("A_target", "level (current)"): dict(),
        ("A_target", "delta y(t+h)-y(t)"): dict(transform="delta"),
        ("A_target", "logit"): dict(transform="logit"),
        ("B_weights", "weights=min(n,300)/300"): dict(weights=True),
        ("B_weights", "weights + low-volume targets"): dict(weights=True, train_target=y_known),
        ("C_2022+", "F2, all history"): dict(),
        ("C_2022+", "F2, trained 2022-06+"): dict(train_from=SUB_START),
        ("C_2022+", "F4 subtypes+RSV, trained 2022-06+"): dict(cols=F4, train_from=SUB_START),
        ("C_2022+", "F4 subtypes+RSV, all history"): dict(cols=F4),
    }
    for (exp, var), kw in runs.items():
        cols = kw.pop("cols", F2)
        rows.append({"h": h, "experiment": exp, "variant": var, **score(rolling(h, cols, **kw))})
        print(rows[-1], flush=True)

m = pd.DataFrame(rows)
ref = m[m["variant"] == "persistence"].set_index("h")["MAE_pp"]
m["skill_MAE_vs_persistence"] = 1 - m["MAE_pp"] / m["h"].map(ref)
m.round(3).to_csv(OUT / "extensions_metrics.csv", index=False)

# ---------------- D. rolling split-conformal intervals ----------------
# Forecasts start in 2019 so that residual history exists before the test window.
# At origin t only residuals whose target week is <= t are used (they are already known).
CAL_WEEKS = 104
iv_rows, iv_all = [], []
for h in HORIZONS:
    o = rolling(h, F2, start=pd.Timestamp("2019-01-01")).set_index("target_date")
    o["abs_res"] = (o["actual"] - o["pred"]).abs()
    o["scale"] = o["lag0"].fillna(o["pred"]).clip(lower=0.02)  # level-scaled: errors grow with level
    o["rel_res"] = o["abs_res"] / o["scale"]
    test = o[o.index >= TEST_START]
    for alpha in (0.2, 0.05):
        for kind in ("absolute", "level-scaled"):
            lo_hi = []
            for t_date, r in test.iterrows():
                cal = o[(o.index <= r["origin"])].tail(CAL_WEEKS)
                res = cal["abs_res"] if kind == "absolute" else cal["rel_res"]
                k = min(len(res), int(np.ceil((len(res) + 1) * (1 - alpha))))
                q = np.sort(res.to_numpy())[k - 1]
                half = q if kind == "absolute" else q * r["scale"]
                lo_hi.append((max(r["pred"] - half, 0), min(r["pred"] + half, 1)))
            lo, hi = np.array(lo_hi).T
            inside = (test["actual"] >= lo) & (test["actual"] <= hi)
            peak = test["actual"] >= test["actual"].quantile(0.75)
            iv_rows.append({"h": h, "nominal": 1 - alpha, "method": kind, "coverage": inside.mean(),
                            "coverage_peak_weeks": inside[peak].mean(), "mean_width_pp": 100 * (hi - lo).mean()})
            iv_all.append(pd.DataFrame({"h": h, "nominal": 1 - alpha, "method": kind, "target_date": test.index,
                                        "actual": test["actual"], "pred": test["pred"], "lo": lo, "hi": hi}))
iv = pd.DataFrame(iv_rows).round(3)
iv.to_csv(OUT / "intervals.csv", index=False)
pd.concat(iv_all).to_csv(OUT / "interval_predictions.csv", index=False)

pd.set_option("display.width", 200)
print(m.round(3).to_string(index=False))
print(iv.to_string(index=False))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = pd.concat(iv_all)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, h in zip(axes, (1, 4)):
        s95 = P[(P["h"] == h) & (P["nominal"] == 0.95) & (P["method"] == "level-scaled")]
        s80 = P[(P["h"] == h) & (P["nominal"] == 0.8) & (P["method"] == "level-scaled")]
        ax.fill_between(s95["target_date"], 100 * s95["lo"], 100 * s95["hi"], color="#1f77b4", alpha=0.15, lw=0, label="95% interval")
        ax.fill_between(s80["target_date"], 100 * s80["lo"], 100 * s80["hi"], color="#1f77b4", alpha=0.3, lw=0, label="80% interval")
        ax.plot(s95["target_date"], 100 * s95["pred"], color="#1f77b4", lw=1.4, label="Ridge F2 forecast")
        ax.plot(s95["target_date"], 100 * s95["actual"], color="#222", lw=1.5, label="actual")
        ax.set_ylabel("positivity rate (%)"); ax.set_title(f"{h}-week-ahead forecast with conformal intervals (level-scaled)")
        ax.legend(frameon=False, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "intervals.png", dpi=130)
except ImportError:
    pass
