"""Positivity-rate forecasting experiment (v3: train / validation / test).

Run from the repo root (after build_dataset_v2.py):
    python experiments/positivity_rate/run_experiment.py          # all models
    python experiments/positivity_rate/run_experiment.py --fast   # skip LSTM

Task: at the end of week t, forecast positivity_rate of week t+h (h = 1, 2, 4).
Only information observed up to week t is a feature (features.py).

Split by target week (config.py):
    train       target < 2023-01-01   used only for fitting
    validation  2023                  every candidate (model x feature set x
                                      hyperparameters x COVID handling) is scored;
                                      the final configuration per horizon is
                                      chosen HERE, by validation MAE only
    test        2024-01-01 ..         reported for the configurations chosen on
                                      validation. Test metrics of all other
                                      candidates are written to a separate
                                      *_EXPLORATORY file and never feed selection.

Evaluation inside validation and test is rolling origin: for every origin t
each model is (re)fitted only on rows whose target week is <= t
(features.train_rows), so the validation origins also train on earlier
validation weeks, exactly as an operational system would.

Outputs (experiments/positivity_rate/results/):
    metrics_validation.csv          all candidates, validation period
    selection.csv                   configurations chosen on validation
    metrics_test.csv                selected configurations + baselines, test period
    metrics_test_all_candidates_EXPLORATORY.csv
    predictions.csv                 every forecast (origin, target_date, actual, pred, period)
    forecasts.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HGB_GRID, HORIZONS, LSTM_HIDDEN, RIDGE_ALPHAS, TEST_START, VAL_START  # noqa: E402
from features import FEATURE_SETS, build_features, frame_for, load_v2  # noqa: E402
from models import BASELINES, candidates, params_str, run_config, score, select_on_validation  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
FAST = "--fast" in sys.argv
KEY = ["h", "model", "features", "train_excl_covid", "params"]


def one(X, y_obs, h, cand, origins):
    o = run_config(X, y_obs, h, cand, origins)
    o["h"], o["model"], o["features"] = h, cand["model"], cand["features"]
    o["train_excl_covid"], o["params"] = cand["excl_covid"], params_str(cand["params"])
    return o


def metrics(P, period):
    rows = []
    for k, g in P[P["period"] == period].groupby(KEY):
        rows.append({**dict(zip(KEY, k)), **score(g)})
    m = pd.DataFrame(rows)
    pers = m[m["model"] == "persistence"].set_index("h")
    m["skill_MAE_vs_persistence"] = 1 - m["MAE_pp"] / m["h"].map(pers["MAE_pp"])
    m["skill_RMSE_vs_persistence"] = 1 - m["RMSE_pp"] / m["h"].map(pers["RMSE_pp"])
    return m.round(4).sort_values(["h", "MAE_pp"])


if __name__ == "__main__":
    df = load_v2()
    F, y_obs = build_features(df)
    jobs = []
    for h in HORIZONS:
        X = frame_for(F, y_obs, h)
        origins = X.index[(X["target_date"] >= VAL_START) & X["target"].notna()]
        for cand in candidates(FEATURE_SETS, RIDGE_ALPHAS, HGB_GRID, LSTM_HIDDEN, fast=FAST):
            jobs.append((X, h, cand, origins))
    print(f"{len(jobs)} rolling-origin runs ...", flush=True)
    res = Parallel(n_jobs=-1, verbose=5)(delayed(one)(X, y_obs, h, c, o) for X, h, c, o in jobs)
    P = pd.concat(res, ignore_index=True)
    P["period"] = np.where(P["target_date"] >= TEST_START, "test", "validation")
    P.to_csv(OUT / "predictions.csv", index=False)

    mval = metrics(P, "validation")
    mval.to_csv(OUT / "metrics_validation.csv", index=False)
    sel = select_on_validation(mval)          # <- validation metrics only
    sel.to_csv(OUT / "selection.csv", index=False)

    mtest_all = metrics(P, "test")
    mtest_all.to_csv(OUT / "metrics_test_all_candidates_EXPLORATORY.csv", index=False)
    chosen = sel[sel["role"].isin(["selected"] + [r for r in sel["role"].unique() if r.count("|") == 0])]
    mtest = mtest_all.merge(chosen[KEY + ["role"]], on=KEY, how="inner")
    base = mtest_all[mtest_all["model"].isin(BASELINES)].assign(role="baseline")
    mtest = pd.concat([mtest, base]).sort_values(["h", "MAE_pp"])
    mval_ref = mval.set_index(KEY)["MAE_pp"].rename("val_MAE_pp")
    mtest = mtest.join(mval_ref, on=KEY)
    mtest.to_csv(OUT / "metrics_test.csv", index=False)

    # Old files from v2 (selection by test) are superseded
    (OUT / "metrics.csv").unlink(missing_ok=True)

    pd.set_option("display.width", 250)
    print("\nSelected on validation:\n", sel[sel.role == "selected"].to_string(index=False))
    print("\nTest metrics (configurations chosen on validation):\n",
          mtest[["h", "role", "model", "features", "train_excl_covid", "params", "val_MAE_pp", "MAE_pp", "RMSE_pp",
                 "skill_MAE_vs_persistence"]].to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(11, 9), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        s = sel[(sel.h == h) & (sel.role == "selected")].iloc[0]
        q = P[(P.h == h) & (P.model == s.model) & (P.features == s.features)
              & (P.train_excl_covid == s.train_excl_covid) & (P.params == s.params)]
        pe = P[(P.h == h) & (P.model == "persistence")]
        ax.axvspan(VAL_START, TEST_START, color="#f2e6c9", alpha=.6, lw=0)
        ax.plot(q.target_date, 100 * q.actual, color="#222", lw=1.6, label="actual")
        ax.plot(q.target_date, 100 * q.pred, color="#1f77b4", lw=1.4, label=f"{s.model} {s.features} (chosen on validation)")
        ax.plot(pe.target_date, 100 * pe.pred, color="#999", lw=1, ls="--", label="persistence")
        ax.set_ylabel("positivity (%)"); ax.set_title(f"h = {h} week(s) ahead  |  shaded = validation 2023, then test")
        ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "forecasts.png", dpi=150)
