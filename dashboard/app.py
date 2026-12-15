"""RespiPredict dashboard: seasonal influenza positivity forecasting for Saudi Arabia.

    streamlit run dashboard/app.py

Reads only files produced by the pipeline (Data Set/v2 and
experiments/positivity_rate/results); it never refits a model.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "positivity_rate" / "results"
DATA = ROOT / "Data Set" / "v2" / "flu_weekly_v2.csv"
VAL_START, TEST_START = pd.Timestamp("2022-01-03"), pd.Timestamp("2024-01-01")

st.set_page_config(page_title="RespiPredict | Influenza forecasting KSA", layout="wide")


@st.cache_data
def load():
    df = pd.read_csv(DATA, parse_dates=["ISO_WEEKSTARTDATE"]).set_index("ISO_WEEKSTARTDATE")
    df["positivity_pct"] = 100 * df["positivity_rate"].where(df["target_valid"] == 1)
    ints = pd.read_csv(RES / "intervals_test.csv", parse_dates=["origin", "target_date"])
    P = pd.read_csv(RES / "predictions.csv", parse_dates=["origin", "target_date"])
    return (df, ints, P, pd.read_csv(RES / "forecast_latest.csv"), pd.read_csv(RES / "metrics_test.csv"),
            pd.read_csv(RES / "bootstrap_test.csv"), pd.read_csv(RES / "conformal_coverage.csv"),
            pd.read_csv(RES / "peaks.csv"), pd.read_csv(RES / "ablation.csv"))


df, ints, P, fc, mtest, boot, cov, peaks, abl = load()
last = df["positivity_pct"].dropna()

st.title("RespiPredict: seasonal influenza forecasting for Saudi Arabia")
st.caption("Weekly influenza test positivity (WHO FluNet, KSA), forecast 1, 2 and 4 weeks ahead with 80% / 95% "
           "conformal prediction intervals. Models were chosen on the 2022-2023 validation period only and evaluated once on 2024 onwards.")

# ------------------------------------------------------------------ KPI row
c = st.columns(4)
c[0].metric(f"Last observed week ({last.index[-1]:%Y-%m-%d})", f"{last.iloc[-1]:.1f}%",
            f"{last.iloc[-1] - last.iloc[-2]:+.1f} pp vs previous week")
for col, r in zip(c[1:], fc.itertuples()):
    col.metric(f"Forecast +{r.h} wk ({r.target_week})", f"{r.forecast_pct:.1f}%")
    col.caption(f"80% PI {r.lo80_pct:.1f} to {r.hi80_pct:.1f}%  ·  95% PI {r.lo95_pct:.1f} to {r.hi95_pct:.1f}%")
st.caption("Model per horizon: " + " · ".join(f"h={r.h}: {r.model}" for r in fc.itertuples()))

tab1, tab2, tab3, tab4 = st.tabs(["Historical data", "Forecasts and intervals", "Model comparison", "Peaks and uncertainty"])

# ------------------------------------------------------------------ history
with tab1:
    lo, hi = st.slider("Period", min_value=df.index.min().to_pydatetime(), max_value=df.index.max().to_pydatetime(),
                       value=(df.index.min().to_pydatetime(), df.index.max().to_pydatetime()), format="YYYY-MM")
    d = df.loc[lo:hi]
    fig = go.Figure()
    fig.add_bar(x=d.index, y=d["SPEC_PROCESSED_NB"], name="specimens tested", marker_color="#c9d6e8", yaxis="y2", opacity=.35)
    fig.add_scatter(x=d.index, y=d["positivity_pct"], name="positivity (%)", line=dict(color="#1f4e79", width=2))
    fig.add_vrect(x0="2020-03-09", x1="2021-06-28", fillcolor="#999", opacity=.12, line_width=0,
                  annotation_text="COVID-19", annotation_position="top left")
    for x0, x1, col, lab in ((VAL_START, TEST_START, "#dd8452", "validation"), (TEST_START, df.index.max(), "#55a868", "test")):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=col, opacity=.07, line_width=0, annotation_text=lab, annotation_position="top left")
    fig.update_layout(height=430, margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.08),
                      yaxis=dict(title="positivity (%)"), yaxis2=dict(title="specimens", overlaying="y", side="right", showgrid=False))
    st.plotly_chart(fig, use_container_width=True)
    d2 = d.assign(season=[f"{(t.year if t.month >= 7 else t.year - 1)}/{(t.year + (1 if t.month >= 7 else 0)) % 100:02d}" for t in d.index])
    s = d2.groupby("season").agg(peak_positivity_pct=("positivity_pct", "max"), peak_week=("positivity_pct", "idxmax"),
                                 specimens=("SPEC_PROCESSED_NB", "sum"), weeks=("positivity_pct", "count"))
    s["peak_week"] = s["peak_week"].dt.date
    st.subheader("Seasons (July to June)")
    st.dataframe(s.round(1), use_container_width=True)

# ------------------------------------------------------------------ forecasts
with tab2:
    h = st.radio("Forecast horizon (weeks ahead)", sorted(ints.h.unique()), horizontal=True)
    show_p = st.checkbox("Show persistence baseline", value=True)
    q = ints[ints.h == h]
    fig = go.Figure()
    fig.add_scatter(x=q.target_date, y=100 * q.hi95, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=q.target_date, y=100 * q.lo95, fill="tonexty", fillcolor="rgba(31,119,180,.13)", line=dict(width=0), name="95% PI")
    fig.add_scatter(x=q.target_date, y=100 * q.hi80, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=q.target_date, y=100 * q.lo80, fill="tonexty", fillcolor="rgba(31,119,180,.28)", line=dict(width=0), name="80% PI")
    fig.add_scatter(x=q.target_date, y=100 * q.actual, name="actual", line=dict(color="#222", width=2))
    fig.add_scatter(x=q.target_date, y=100 * q.pred, name=f"forecast: {q.model.iloc[0]}", line=dict(color="#1f77b4", width=2))
    if show_p:
        p = P[(P.h == h) & (P.model == "persistence") & (P.target_date >= TEST_START)]
        fig.add_scatter(x=p.target_date, y=100 * p.pred, name="persistence", line=dict(color="#999", dash="dash"))
    r = fc[fc.h == h].iloc[0]
    fig.add_scatter(x=[pd.Timestamp(r.target_week)], y=[r.forecast_pct], mode="markers", name="latest forecast",
                    marker=dict(color="#c44e52", size=11, symbol="diamond"),
                    error_y=dict(type="data", symmetric=False, array=[r.hi95_pct - r.forecast_pct],
                                 arrayminus=[r.forecast_pct - r.lo95_pct], color="#c44e52"))
    fig.update_layout(height=460, margin=dict(t=30, b=10), yaxis_title="positivity (%)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    cc = cov[(cov.h == h) & (cov.which == "selected") & (cov.method == "level-scaled") & cov.calibration.str.startswith("rolling")]
    st.caption("Level-scaled rolling conformal intervals: half-width = empirical quantile of the 104 most recent realised errors, "
               "each divided by max(positivity at the origin, 2%), times the current level. "
               + " · ".join(f"{int(100 * r.nominal)}% nominal -> {100 * r.coverage:.0f}% observed coverage, mean width {r.mean_width_pp:.1f} pp"
                            for r in cc.itertuples()))

# ------------------------------------------------------------------ comparison
with tab3:
    st.subheader("Test period (2024+): configurations chosen on validation")
    t = mtest[["h", "role", "model", "features", "params", "train_excl_covid", "val_MAE_pp", "MAE_pp", "RMSE_pp",
               "skill_MAE_vs_persistence"]].copy()
    t["skill_MAE_vs_persistence"] = (100 * t["skill_MAE_vs_persistence"]).round(1).astype(str) + "%"
    st.dataframe(t.round(3), use_container_width=True, hide_index=True)
    st.subheader("Is the gain over persistence statistically significant? (moving-block bootstrap, 8-week blocks)")
    b = boot[(boot.period == "test")][["h", "role", "config", "MAE_model_pp", "MAE_persistence_pp", "diff_pp", "diff_CI95_low",
                                        "diff_CI95_high", "p_bootstrap", "p_DM", "significant_5pct"]]
    st.dataframe(b.round(3), use_container_width=True, hide_index=True)
    st.subheader("Feature ablation (test MAE, pp): does weather help?")
    a = abl[(abl.period == "test") & abl.features.str.startswith("F")].pivot_table(index=["h", "family"], columns="features", values="MAE_pp").round(3)
    st.dataframe(a, use_container_width=True)

# ------------------------------------------------------------------ peaks
with tab4:
    st.subheader("Peak timing and magnitude")
    st.dataframe(peaks, use_container_width=True, hide_index=True)
    st.subheader("Prediction-interval coverage (test)")
    st.dataframe(cov, use_container_width=True, hide_index=True)
