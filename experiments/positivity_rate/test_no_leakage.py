"""Automatic leakage checks for the v2 pipeline. Run from the repo root:
    python -m pytest experiments/positivity_rate/test_no_leakage.py -q
(or plain `python experiments/positivity_rate/test_no_leakage.py`).

Each test targets one leakage route found in the v1 scripts."""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import CLIM_WINDOW, HORIZONS, TEST_START  # noqa: E402
from features import FEATURE_SETS, SEASONAL, build_features, frame_for, load_v2, train_rows  # noqa: E402

DF = load_v2()
ALL_FEATURES = sorted(set(sum(FEATURE_SETS.values(), [])))


def test_features_do_not_see_the_future():
    """v1: unshifted roll4 and bfill used future weeks. Scramble every value
    after a cut-off; features up to the cut-off must not change at all."""
    rng = np.random.default_rng(0)
    F0, _ = build_features(DF)
    for cut in DF.index[[60, 180, 300, 420]]:
        d = DF.copy()
        after = d.index > cut
        num = d.select_dtypes("number").columns
        d[num] = d[num].astype(float)
        d.loc[after, num] = rng.uniform(0, 1000, size=(after.sum(), len(num)))
        F1, _ = build_features(d)
        pd.testing.assert_frame_equal(F0.loc[:cut, ALL_FEATURES], F1.loc[:cut, ALL_FEATURES])


def test_target_week_values_are_not_features():
    """v1: positivity_rate(t) was a feature for INF_ALL(t). Changing only the
    target week t+h must leave the feature row at origin t unchanged."""
    F0, _ = build_features(DF)
    for h in HORIZONS:
        for i in (100, 250, 400):
            t, target_week = DF.index[i], DF.index[i + h]
            d = DF.copy()
            for c in ["INF_ALL", "INF_A", "INF_B", "INF_NEGATIVE", "SPEC_PROCESSED_NB", "positivity_rate", "share_A", "log_tests"]:
                d.loc[target_week, c] = d.loc[target_week, c] * 3 + 7
            F1, _ = build_features(d)
            pd.testing.assert_series_equal(F0.loc[t, ALL_FEATURES], F1.loc[t, ALL_FEATURES])


def test_training_fold_only_holds_observed_targets():
    """Rolling origin: no training row may have a target later than the origin."""
    F, y = build_features(DF)
    for h in HORIZONS:
        X = frame_for(F, y, h)
        for t in X.index[X["target_date"] >= TEST_START][::10]:
            tr = train_rows(X, t)
            assert tr["target_date"].max() <= t
            assert tr["target"].notna().all()


def test_seasonal_features_are_calendar_only():
    F, y = build_features(DF)
    X = frame_for(F, y, 4)
    d = DF.copy(); d.loc[:, "positivity_rate"] = 0.5
    F2, y2 = build_features(d)
    pd.testing.assert_frame_equal(X[SEASONAL], frame_for(F2, y2, 4)[SEASONAL])


def test_weather_climatology_precedes_test_period():
    """Anomaly baselines must be computed from years before the test window."""
    assert all(end < TEST_START.year for _, end in CLIM_WINDOW.values())


def test_missing_values_are_not_silently_zero():
    """v1 filled every blank INF_ALL with 0 and interpolated missing weeks."""
    status = DF["inf_all_status"]
    assert DF.loc[status.isin(["unknown", "missing_week"]), "positivity_rate"].isna().all()
    assert (DF.loc[status == "implied_zero", "INF_NEGATIVE"] == DF.loc[status == "implied_zero", "SPEC_PROCESSED_NB"]).all()
    assert (DF["inf_all_zero_inferred"] == (status == "implied_zero")).all()
    assert DF.loc[DF["inf_all_zero_inferred"] == 1, "INF_ALL_raw"].isna().all()   # original value preserved
    assert DF.loc[status == "reported", "INF_ALL_raw"].notna().all()
    assert len(pd.date_range(DF.index.min(), DF.index.max(), freq="7D")) == len(DF)  # no week dropped


def test_scalers_and_imputers_are_fitted_inside_the_fold():
    """v1: min-max over the full series. In run_experiment.py every learned
    statistic must sit inside a Pipeline or a per-fold fit, never at module level."""
    src = (HERE / "run_experiment.py").read_text()
    tree = ast.parse(src)
    top_level_calls = [n for n in tree.body if isinstance(n, (ast.Assign, ast.Expr))]
    names = " ".join(ast.unparse(n) for n in top_level_calls)
    for forbidden in ("MinMaxScaler", "StandardScaler()", ".fit(", "fit_transform", "bfill", "interpolate"):
        assert forbidden not in names, forbidden
    assert "bfill" not in src and "interpolate(" not in src


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
