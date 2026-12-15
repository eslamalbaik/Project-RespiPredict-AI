"""Operational forecast from the last observed week, as the dashboard shows it.
Run after run_experiment.py:
    python experiments/positivity_rate/forecast_latest.py

For each horizon the configuration chosen on validation is refitted on all
weeks whose target is already observed, and the forecast for week last+h gets
a rolling conformal interval built from the 52 most recent realised errors of
that same configuration (from results/predictions.csv).

Output: results/forecast_latest.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import conformal_quantile  # noqa: E402
from config import HORIZONS, PI_LEVELS, PI_ROLLING_WINDOW  # noqa: E402
from features import FEATURE_SETS, build_features, frame_for, load_v2  # noqa: E402
from models import run_config  # noqa: E402
from sensitivity_min_specimens import parse  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"

if __name__ == "__main__":
    df = load_v2()
    F, y = build_features(df)
    sel = pd.read_csv(OUT / "selection.csv")
    sel["params"] = sel["params"].fillna("-")
    P = pd.read_csv(OUT / "predictions.csv", parse_dates=["origin", "target_date"])
    P["params"] = P["params"].fillna("-")
    last = df.index.max()
    rows = []
    for h in HORIZONS:
        r = sel[(sel.h == h) & (sel.role == "selected")].iloc[0]
        X = frame_for(F, y, h)
        cand = dict(model=r.model, features=r.features, cols=FEATURE_SETS.get(r.features),
                    excl_covid=bool(r.train_excl_covid), params=parse(r.params))
        o = run_config(X, y, h, cand, [last], require_actual=False).iloc[0]
        past = P[(P.h == h) & (P.model == r.model) & (P.features == r.features)
                 & (P.train_excl_covid == r.train_excl_covid) & (P.params == r.params)].sort_values("target_date")
        res = (past.actual - past.pred).abs().iloc[-PI_ROLLING_WINDOW:]
        row = {"origin": last.date(), "h": h, "target_week": (last + pd.Timedelta(weeks=h)).date(),
               "model": f"{r.model} [{r.features}, {r.params}]", "forecast_pct": 100 * o.pred,
               "last_observed_pct": 100 * y.dropna().iloc[-1]}
        for lvl in PI_LEVELS:
            q = conformal_quantile(res, lvl)
            row[f"lo{int(lvl * 100)}_pct"] = 100 * max(0.0, o.pred - q)
            row[f"hi{int(lvl * 100)}_pct"] = 100 * min(1.0, o.pred + q)
        rows.append(row)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(OUT / "forecast_latest.csv", index=False)
    print(out.to_string(index=False))
