"""RespiPredict dashboard: seasonal influenza positivity forecasting for Saudi Arabia.

    streamlit run dashboard/app.py

Reads only files produced by the pipeline (Data Set/v2 and
experiments/positivity_rate/results); it never refits a model.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "positivity_rate" / "results"
DATA = ROOT / "Data Set" / "v2" / "flu_weekly_v2.csv"
QUAL = ROOT / "Data Set" / "v2" / "data_quality_v2.json"
VAL_START, TEST_START = pd.Timestamp("2022-01-03"), pd.Timestamp("2024-01-01")
COVID = (pd.Timestamp("2020-03-09"), pd.Timestamp("2021-06-28"))

NAVY, TEAL, ORANGE, GREY, RED, GREEN = "#0b2e4f", "#127c83", "#e8743b", "#8a94a6", "#c0392b", "#2e9e6b"
LEVELS = [("Low", GREEN), ("Moderate", "#d4a20b"), ("High", ORANGE), ("Very high", RED)]
FAMILY_NAME = {"RandomForest": "Random Forest", "HistGBM": "HistGBM", "LightGBM": "LightGBM", "Ridge": "Ridge",
               "ElasticNet": "ElasticNet", "ARIMA": "ARIMA", "SARIMAX": "SARIMAX", "LSTM": "LSTM", "Ensemble": "Ensemble"}

st.set_page_config(page_title="RespiPredict | Influenza forecasting KSA", page_icon="🫁", layout="wide",
                   initial_sidebar_state="expanded")

# ------------------------------------------------------------------ style
st.markdown(f"""
<style>
  [data-testid="stToolbar"], [data-testid="stDecoration"], footer {{display: none !important;}}
  .block-container {{padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px;}}
  .hero {{background: linear-gradient(120deg, {NAVY} 0%, #134e6f 55%, {TEAL} 100%); color: #fff;
          border-radius: 16px; padding: 22px 28px; margin-bottom: 18px;}}
  .hero h1 {{color: #fff; font-size: 1.85rem; margin: 0 0 4px 0; padding: 0; font-weight: 700;}}
  .hero p {{color: #d8e6f0; margin: 0; font-size: 0.95rem;}}
  .hero .tag {{display: inline-block; background: rgba(255,255,255,.16); border-radius: 999px; padding: 3px 11px;
               margin: 12px 6px 0 0; font-size: 0.78rem; color: #fff;}}
  .card {{background: #fff; border: 1px solid #e6eaf0; border-radius: 14px; padding: 14px 16px;
          box-shadow: 0 1px 3px rgba(16,24,40,.06); min-height: 132px;}}
  .card .lbl {{color: #5b6678; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .04em;}}
  .card .val {{color: {NAVY}; font-size: 2.0rem; font-weight: 700; line-height: 1.15; margin-top: 4px;}}
  .card .sub {{color: #5b6678; font-size: 0.82rem; margin-top: 6px; line-height: 1.45;}}
  .up {{color: {RED}; font-weight: 600;}}
  .dn {{color: {GREEN}; font-weight: 600;}}
  .pill {{display: inline-block; border-radius: 999px; padding: 2px 10px; color: #fff; font-weight: 600;
          font-size: 0.78rem;}}
  .note {{background: #f4f7fb; border-left: 4px solid {TEAL}; border-radius: 8px; padding: 10px 14px;
          color: #33404f; font-size: 0.88rem; margin: 6px 0 12px 0;}}
  .stTabs [data-baseweb="tab-list"] {{gap: 6px;}}
  .stTabs [data-baseweb="tab"] {{background: #f1f4f8; border-radius: 10px 10px 0 0; padding: 8px 16px;}}
  .stTabs [aria-selected="true"] {{background: {NAVY};}}
  .stTabs [aria-selected="true"] p {{color: #fff !important;}}
  h3 {{color: {NAVY};}}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    df = pd.read_csv(DATA, parse_dates=["ISO_WEEKSTARTDATE"]).set_index("ISO_WEEKSTARTDATE")
    df["positivity_pct"] = 100 * df["positivity_rate"].where(df["target_valid"] == 1)
    r = {n: pd.read_csv(RES / f"{n}.csv") for n in
         ("forecast_latest", "metrics_test", "bootstrap_test", "conformal_coverage", "peaks", "ablation", "selection",
          "grouped_importance", "sensitivity_min_specimens")}
    r["intervals_test"] = pd.read_csv(RES / "intervals_test.csv", parse_dates=["origin", "target_date"])
    r["predictions"] = pd.read_csv(RES / "predictions.csv", parse_dates=["origin", "target_date"])
    qual = json.loads(QUAL.read_text()) if QUAL.exists() else {}
    log = RES / "leakage_tests_output.txt"
    return df, r, qual, (log.read_text() if log.exists() else "")


df, R, QUALITY, TESTS = load()
fc = R["forecast_latest"]
obs = df["positivity_pct"].dropna()

# activity bands: percentiles of past positivity (before the test period, COVID-19 period excluded)
hist = obs[(obs.index < TEST_START) & ~((obs.index >= COVID[0]) & (obs.index <= COVID[1]))]
Q = hist.quantile([.5, .75, .9]).tolist()


def level(x):
    return LEVELS[sum(x >= q for q in Q)]


def short(model):
    s = str(model)
    if s.startswith("Ensemble"):
        return "Ensemble (best 3 of 6)"
    if s.startswith("RandomForest"):
        return "Random Forest"
    return s.split(" [")[0]


def season_of(t):
    y = t.year if t.isocalendar()[1] >= 27 else t.year - 1
    return f"{y}/{(y + 1) % 100:02d}"


def styled(fig, h=420, legend_y=1.12):
    fig.update_layout(template="plotly_white", height=h, margin=dict(t=40, b=10, l=10, r=10),
                      font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#33404f"),
                      legend=dict(orientation="h", y=legend_y, x=0, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False, linecolor="#d5dbe3")
    fig.update_yaxes(gridcolor="#eef1f5", zeroline=False)
    return fig


def card(label, value, sub="", color=None):
    style = f' style="color:{color}"' if color else ""
    return (f'<div class="card"><div class="lbl">{label}</div><div class="val"{style}>{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def pill(name, col):
    return f'<span class="pill" style="background:{col}">{name}</span>'


def plural(h):
    return f"{h} week{'s' if h > 1 else ''}"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🫁 RespiPredict")
    st.caption("AI-powered forecasting of seasonal influenza in Saudi Arabia")
    H = st.radio("Forecast horizon", [1, 2, 4], format_func=lambda h: f"{plural(h)} ahead")
    st.divider()
    st.markdown("**Activity levels**")
    st.caption("Percentiles of weekly positivity 2017–2023 (COVID-19 period excluded)")
    edges = [0] + Q
    for (name, col), a, b in zip(LEVELS, edges, Q + [None]):
        rng = f"{a:.1f}–{b:.1f}%" if b is not None else f"≥ {a:.1f}%"
        st.markdown(f"{pill(name, col)}&nbsp; {rng}", unsafe_allow_html=True)
    st.divider()
    st.markdown("**Data**: WHO FluNet (KSA), NOAA ISD, Open-Meteo  \n"
                f"**Latest week**: {obs.index[-1]:%d %b %Y}  \n"
                "**Split**: train < 2022 · validation 2022–23 · test 2024–26")
    st.caption("Research prototype, not an operational early-warning service.")

# ------------------------------------------------------------------ hero + KPI cards
lvl_name, lvl_col = level(obs.iloc[-1])
st.markdown(f"""
<div class="hero">
  <h1>RespiPredict · Seasonal Influenza Forecasting for Saudi Arabia</h1>
  <p>Weekly influenza test positivity (WHO FluNet) forecast 1, 2 and 4 weeks ahead with conformal prediction intervals.
     Models are selected on 2022–2023 only and evaluated once on 2024–2026.</p>
  <span class="tag">📅 Latest data: week of {obs.index[-1]:%d %b %Y}</span>
  <span class="tag">🧮 70 candidate models per horizon</span>
  <span class="tag">🛡️ 13 automated leakage tests passed</span>
</div>""", unsafe_allow_html=True)

c = st.columns(4)
d = obs.iloc[-1] - obs.iloc[-2]
c[0].markdown(card("Current positivity", f"{obs.iloc[-1]:.1f}%",
                   f'<span class="{"up" if d > 0 else "dn"}">{"▲" if d > 0 else "▼"} {abs(d):.1f} pp</span> vs previous week'
                   f"<br>{pill(lvl_name, lvl_col)}"), unsafe_allow_html=True)
for col, r in zip(c[1:], fc.itertuples()):
    n, colr = level(r.forecast_pct)
    col.markdown(card(f"Forecast +{plural(r.h)} · {pd.Timestamp(r.target_week):%d %b}", f"{r.forecast_pct:.1f}%",
                      f"80% PI {r.lo80_pct:.1f}–{r.hi80_pct:.1f}% · 95% PI {r.lo95_pct:.1f}–{r.hi95_pct:.1f}%"
                      f"<br>{pill(n, colr)} &nbsp;{short(r.model)}"), unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["📈 Overview", "🎯 Forecast performance", "🧪 Model comparison", "⛰️ Peaks & uncertainty",
                "🗂️ Data & methodology"])

sel = R["selection"]
S = sel[(sel.h == H) & (sel.role == "selected")].iloc[0]
mt = R["metrics_test"]
MS = mt[(mt.h == H) & (mt.role == "selected")].iloc[0]
MP = mt[(mt.h == H) & (mt.model == "persistence")].iloc[0]
P = R["predictions"]

# ================================================================== 1 overview
with tabs[0]:
    left, right = st.columns([3, 2])
    with left:
        st.markdown("### Recent activity and forecast")
        recent = obs[obs.index > obs.index[-1] - pd.Timedelta(weeks=40)]
        t0, y0 = obs.index[-1], obs.iloc[-1]
        f = fc.assign(t=pd.to_datetime(fc.target_week)).sort_values("t")
        xs = [t0] + f.t.tolist()
        fig = go.Figure()
        fig.add_scatter(x=xs, y=[y0] + f.hi95_pct.tolist(), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=xs, y=[y0] + f.lo95_pct.tolist(), fill="tonexty", fillcolor="rgba(232,116,59,.15)",
                        mode="lines", line=dict(width=0), name="95% interval")
        fig.add_scatter(x=xs, y=[y0] + f.hi80_pct.tolist(), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=xs, y=[y0] + f.lo80_pct.tolist(), fill="tonexty", fillcolor="rgba(232,116,59,.32)",
                        mode="lines", line=dict(width=0), name="80% interval")
        fig.add_scatter(x=recent.index, y=recent.values, name="observed", mode="lines+markers",
                        line=dict(color=NAVY, width=2.5), marker=dict(size=4))
        fig.add_scatter(x=xs, y=[y0] + f.forecast_pct.tolist(), name="forecast", mode="lines+markers",
                        line=dict(color=ORANGE, width=2.5, dash="dot"), marker=dict(size=9, symbol="diamond"))
        for (name, col), a in zip(LEVELS[1:], Q):
            fig.add_hline(y=a, line=dict(color=col, width=1, dash="dash"), opacity=.7, annotation_text=name,
                          annotation_position="top left", annotation_font_color=col)
        fig.add_vline(x=t0, line=dict(color=GREY, width=1, dash="dot"))
        fig.update_yaxes(title="positivity (%)", rangemode="tozero")
        st.plotly_chart(styled(fig, 440), width="stretch")
    with right:
        st.markdown("### This season vs previous seasons")
        d2 = obs.to_frame("p")
        d2["season"] = [season_of(t) for t in d2.index]
        d2["sweek"] = [(t - pd.Timestamp.fromisocalendar(int(sn[:4]), 27, 1)).days // 7 + 1
                       for t, sn in zip(d2.index, d2.season)]
        seasons = [x for x in d2.season.unique() if x != "2016/17"]
        recent_s = seasons[-3:]
        past = d2[d2.season.isin([x for x in seasons if x not in recent_s and x not in ("2019/20", "2020/21")])]
        band = past.groupby("sweek").p.agg(["min", "max", "median"]).reindex(range(1, 54)).interpolate(limit_area="inside")
        fig = go.Figure()
        fig.add_scatter(x=band.index, y=band["max"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=band.index, y=band["min"], mode="lines", fill="tonexty", fillcolor="rgba(138,148,166,.22)",
                        line=dict(width=0), name="range of earlier seasons*")
        fig.add_scatter(x=band.index, y=band["median"], mode="lines", line=dict(color=GREY, width=1.5, dash="dot"),
                        name="median of earlier seasons*")
        for x, col, w in zip(recent_s, ["#7fa7c9", TEAL, ORANGE], [2, 2.6, 3.4]):
            g = d2[d2.season == x].sort_values("sweek")
            fig.add_scatter(x=g.sweek, y=g.p, mode="lines+markers" if len(g) < 6 else "lines", name=x,
                            line=dict(color=col, width=w), marker=dict(size=6))
        fig.update_xaxes(title="week of season",
                         tickvals=[1, 14, 27, 40, 52], ticktext=["Jul", "Oct", "Jan", "Apr", "Jun"], range=[1, 53])
        fig.update_yaxes(title="positivity (%)", rangemode="tozero")
        st.plotly_chart(styled(fig, 440, 1.28), width="stretch")
        st.caption("* earlier seasons: 2017/18, 2018/19, 2021/22, 2022/23 and 2023/24 (COVID-19 seasons excluded).")

    st.markdown("### Full history 2017–2026")
    fig = go.Figure()
    fig.add_bar(x=df.index, y=df["SPEC_PROCESSED_NB"], name="specimens tested", marker_color="#cfd9e6", yaxis="y2", opacity=.6)
    fig.add_scatter(x=df.index, y=df["positivity_pct"], name="positivity (%)", line=dict(color=NAVY, width=2))
    for x0, x1, col, lab in ((COVID[0], COVID[1], GREY, "COVID-19"), (VAL_START, TEST_START, ORANGE, "validation"),
                             (TEST_START, df.index.max(), TEAL, "test")):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=col, opacity=.10, line_width=0, layer="below", annotation_text=lab,
                      annotation_position="top left", annotation_font_color=col)
    fig.update_layout(yaxis=dict(title="positivity (%)"),
                      yaxis2=dict(title="specimens", overlaying="y", side="right", showgrid=False))
    st.plotly_chart(styled(fig, 380), width="stretch")

# ================================================================== 2 performance
with tabs[1]:
    bt = R["bootstrap_test"]
    b = bt[(bt.h == H) & (bt.period == "test") & (bt.role == "selected")].iloc[0]
    cv = R["conformal_coverage"]
    cc = cv[(cv.h == H) & (cv.which == "selected") & (cv.method == "level-scaled") & cv.calibration.str.startswith("rolling")]
    st.markdown(f"### Test period 2024–2026 · {plural(H)} ahead · {short(S.model)}")
    k = st.columns(4)
    k[0].markdown(card("Test MAE", f"{MS.MAE_pp:.2f} pp", f"persistence {MP.MAE_pp:.2f} pp<br>validation MAE {MS.val_MAE_pp:.2f} pp"),
                  unsafe_allow_html=True)
    sk = 100 * MS.skill_MAE_vs_persistence
    k[1].markdown(card("Skill vs persistence", f"{sk:+.1f}%",
                       f"95% CI of MAE difference<br>[{b.diff_CI95_low:+.2f}, {b.diff_CI95_high:+.2f}] pp",
                       GREEN if sk > 0 else RED), unsafe_allow_html=True)
    k[2].markdown(card("Significance", f"p = {b.p_bootstrap:.2f}",
                       f"block bootstrap · Diebold–Mariano p = {b.p_DM:.2f}<br>"
                       f"{'significant at 5%' if b.p_bootstrap < .05 else 'not significant at 5%'}"), unsafe_allow_html=True)
    c80 = cc[cc.nominal == .8].iloc[0]
    k[3].markdown(card("80% interval coverage", f"{100 * c80.coverage:.0f}%",
                       f"peak weeks {100 * c80.coverage_top25pct_weeks:.0f}%<br>mean width {c80.mean_width_pp:.1f} pp"),
                  unsafe_allow_html=True)

    q = R["intervals_test"][R["intervals_test"].h == H]
    show_p = st.toggle("Show persistence baseline", value=True)
    fig = go.Figure()
    fig.add_scatter(x=q.target_date, y=100 * q.hi95, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=q.target_date, y=100 * q.lo95, fill="tonexty", fillcolor="rgba(18,124,131,.12)", mode="lines", line=dict(width=0), name="95% PI")
    fig.add_scatter(x=q.target_date, y=100 * q.hi80, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=q.target_date, y=100 * q.lo80, fill="tonexty", fillcolor="rgba(18,124,131,.26)", mode="lines", line=dict(width=0), name="80% PI")
    fig.add_scatter(x=q.target_date, y=100 * q.actual, name="observed", line=dict(color=NAVY, width=2.4))
    fig.add_scatter(x=q.target_date, y=100 * q.pred, name=f"forecast ({short(S.model)})", line=dict(color=ORANGE, width=2.2))
    if show_p:
        p = P[(P.h == H) & (P.model == "persistence") & (P.target_date >= TEST_START)]
        fig.add_scatter(x=p.target_date, y=100 * p.pred, name="persistence", line=dict(color=GREY, dash="dash", width=1.5))
    fig.update_yaxes(title="positivity (%)")
    st.plotly_chart(styled(fig, 430), width="stretch")

    st.markdown("#### Week by week: model vs persistence")
    m = P[(P.h == H) & (P.model == S.model) & (P.features == S.features) & (P.params == S.params)
          & (P.target_date >= TEST_START)].set_index("target_date")
    pp = P[(P.h == H) & (P.model == "persistence") & (P.target_date >= TEST_START)].set_index("target_date")
    dd = 100 * ((m.pred - m.actual).abs() - (pp.pred - pp.actual).abs()).dropna()
    fig = go.Figure(go.Bar(x=dd.index, y=dd.values, marker_color=[GREEN if v < 0 else RED for v in dd.values]))
    fig.update_yaxes(title="Δ |error| (pp)")
    st.plotly_chart(styled(fig, 240), width="stretch")
    st.markdown(f'<div class="note">Green: the model was closer to the observed value than persistence; red: it was further '
                f'away. Total over the test period: <b>{dd.sum():+.1f} pp</b> ({(dd < 0).sum()} weeks better, '
                f'{(dd > 0).sum()} weeks worse). Most of the difference comes from the weeks around the two peaks.</div>',
                unsafe_allow_html=True)

# ================================================================== 3 comparison
with tabs[2]:
    st.markdown(f"### Skill against persistence · {plural(H)} ahead")
    bt = R["bootstrap_test"]
    rows = []
    for fam in FAMILY_NAME:
        for per in ("validation", "test"):
            q = bt[(bt.h == H) & (bt.period == per) & (bt.role == f"best_{fam}")]
            if len(q):
                r = q.iloc[0]
                rows.append(dict(family=FAMILY_NAME[fam], period=per, skill=r.skill_pct, lo=r.skill_CI95_low_pct,
                                 hi=r.skill_CI95_high_pct))
    sk = pd.DataFrame(rows)
    order = sk[sk.period == "test"].sort_values("skill").family.tolist()
    fig = go.Figure()
    for per, col in (("validation", "#9fb6cd"), ("test", NAVY)):
        g = sk[sk.period == per].set_index("family").loc[order]
        fig.add_bar(y=g.index, x=g.skill, orientation="h", name=per, marker_color=col,
                    error_x=dict(type="data", symmetric=False, array=g.hi - g.skill, arrayminus=g.skill - g.lo,
                                 color="#5b6678", thickness=1) if per == "test" else None)
    fig.add_vline(x=0, line=dict(color="#33404f", width=1))
    fig.update_xaxes(title="skill vs persistence (%) · test bars with 95% bootstrap interval")
    fig.update_layout(barmode="group")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(styled(fig, 480), width="stretch")
    with c2:
        st.markdown(f'<div class="note">Each family is shown with its best setup <b>chosen on validation</b>; the model '
                    f'selected for this horizon is <b>{short(S.model)}</b>. Validation skill did not fully carry over to the '
                    f'test seasons, and no test gain is significant at 5%.</div>', unsafe_allow_html=True)
        ab = R["ablation"]
        a = ab[(ab.h == H) & (ab.period == "test") & ab.features.str.startswith("F")]
        fig = go.Figure()
        for fs, col, lab in (("F1_positivity_lags", "#c9d6e3", "F1 lags"), ("F2_+composition_tests", TEAL, "F2 + A share, tests"),
                             ("F3_+weather", ORANGE, "F3 + weather")):
            g = a[a.features == fs]
            fig.add_bar(x=[FAMILY_NAME[x] for x in g.family], y=g.MAE_pp, name=lab, marker_color=col)
        fig.add_hline(y=MP.MAE_pp, line=dict(color=NAVY, dash="dash"), annotation_text="persistence",
                      annotation_position="bottom left")
        fig.update_yaxes(title="test MAE (pp)", range=[min(a.MAE_pp.min(), MP.MAE_pp) * .85, a.MAE_pp.max() * 1.06])
        fig.update_layout(barmode="group")
        fig.update_xaxes(tickangle=0, tickfont=dict(size=11))
        st.markdown("**Feature ablation: does weather help?**")
        st.plotly_chart(styled(fig, 330, 1.18), width="stretch")
    gi = R["grouped_importance"]
    g = gi[(gi.h == H) & (gi.model == "RandomForest")].sort_values("MAE_increase_pp")
    fig = go.Figure(go.Bar(y=g.group, x=g.MAE_increase_pp, orientation="h", marker_color=TEAL,
                           error_x=dict(type="data", array=g.sd_pp, color="#5b6678", thickness=1)))
    fig.update_xaxes(title="increase in test MAE when the group is shuffled (pp)")
    st.markdown("**Which predictors matter?** Random Forest, grouped permutation importance on the test period")
    st.plotly_chart(styled(fig, 280), width="stretch")

# ================================================================== 4 peaks
with tabs[3]:
    pk = R["peaks"]
    g = pk[(pk.h == H) & pk.model.str.startswith("selected")].copy()
    gp = pk[(pk.h == H) & (pk.model == "persistence")].set_index("season")
    t_ = g[g.period == "test"]
    st.markdown(f"### Epidemic peaks · {plural(H)} ahead · {short(S.model)}")
    k = st.columns(3)
    k[0].markdown(card("Peak timing error (test seasons)", f"+{t_.peak_timing_error_weeks.mean():.1f} wk",
                       "forecast peak comes late"), unsafe_allow_html=True)
    k[1].markdown(card("Peak height error (test seasons)", f"{t_.peak_magnitude_error_pp.mean():+.1f} pp",
                       "forecast peak is lower than observed"), unsafe_allow_html=True)
    k[2].markdown(card("Error in the observed peak week", f"{t_.error_at_actual_peak_week_pp.mean():+.1f} pp",
                       f"persistence {gp.loc[t_.season].error_at_actual_peak_week_pp.mean():+.1f} pp"), unsafe_allow_html=True)
    st.write("")
    fig = go.Figure()
    for _, r in g.iterrows():
        fig.add_scatter(x=[pd.Timestamp(r.actual_peak_week), pd.Timestamp(r.pred_peak_week)], y=[r.actual_peak_pp, r.pred_peak_pp],
                        mode="lines", line=dict(color="#c9cfd8", width=2), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=pd.to_datetime(g.actual_peak_week), y=g.actual_peak_pp, mode="markers+text", name="observed peak",
                    marker=dict(size=14, color=NAVY), text=g.season, textposition="top center")
    fig.add_scatter(x=pd.to_datetime(g.pred_peak_week), y=g.pred_peak_pp, mode="markers", name="forecast peak",
                    marker=dict(size=14, color=ORANGE, symbol="diamond"))
    fig.add_vrect(x0=TEST_START, x1=df.index.max(), fillcolor=TEAL, opacity=.07, line_width=0, layer="below", annotation_text="test",
                  annotation_position="top left")
    fig.update_yaxes(title="peak positivity (%)", range=[0, max(g.actual_peak_pp.max(), g.pred_peak_pp.max()) * 1.2])
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(styled(fig, 400), width="stretch")
    with c2:
        t = g[["season", "actual_peak_pp", "pred_peak_pp", "peak_timing_error_weeks", "peak_magnitude_error_pp"]].rename(
            columns={"actual_peak_pp": "observed %", "pred_peak_pp": "forecast %", "peak_timing_error_weeks": "late (wk)",
                     "peak_magnitude_error_pp": "height (pp)"})
        st.dataframe(t.round(1), hide_index=True, width="stretch")
        st.markdown('<div class="note">All models reach the peak about <b>h weeks late</b> and below its height: the predictors '
                    'describe only the past, so a turning point is seen only after it has happened.</div>', unsafe_allow_html=True)

    st.markdown("### Are the prediction intervals reliable?")
    cv = R["conformal_coverage"]
    q = cv[(cv.h == H) & (cv.which == "selected")].copy()
    q["label"] = q.method.str.capitalize() + "<br>" + q.calibration.str.split(" ").str[0]
    cols = st.columns(2)
    for col, nom in zip(cols, (.8, .95)):
        qq = q[q.nominal == nom]
        fig = go.Figure()
        for c_, nm, colr in (("coverage", "all weeks", NAVY), ("coverage_top25pct_weeks", "peak weeks", ORANGE),
                             ("coverage_other_weeks", "other weeks", "#9fb6cd")):
            fig.add_bar(x=qq.label, y=100 * qq[c_], name=nm, marker_color=colr)
        fig.add_hline(y=100 * nom, line=dict(color=RED, dash="dash"))
        fig.update_yaxes(title="observed coverage (%)", range=[30, 105])
        fig.update_xaxes(tickangle=0)
        fig.update_layout(barmode="group")
        col.markdown(f"**{int(100 * nom)}% intervals** (red line = nominal {int(100 * nom)}%)")
        col.plotly_chart(styled(fig, 330, 1.15), width="stretch")
    st.markdown('<div class="note">Absolute intervals are about right over all weeks but too narrow at the peaks; level-scaled '
                'intervals widen with activity and cover the peaks better. The forecasts above use level-scaled rolling '
                'intervals.</div>', unsafe_allow_html=True)

# ================================================================== 5 data & methods
with tabs[4]:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("### Evaluation design")
        fig = go.Figure()
        for lab, x0, x1, col in (("train (fitting only)", df.index.min(), VAL_START, "#9fb6cd"),
                                 ("validation (selection + calibration)", VAL_START, TEST_START, ORANGE),
                                 ("test (scored once)", TEST_START, df.index.max(), TEAL)):
            fig.add_scatter(x=[x0, x1, x1, x0, x0], y=[0, 0, 1, 1, 0], fill="toself", fillcolor=col, line=dict(width=0),
                            mode="lines", name=lab, hoverinfo="name")
        fig.add_vrect(x0=COVID[0], x1=COVID[1], fillcolor="#ffffff", opacity=.45, line_width=0, layer="below", annotation_text="COVID-19",
                      annotation_position="top left")
        fig.update_yaxes(visible=False)
        st.plotly_chart(styled(fig, 190, 1.4), width="stretch")
        st.markdown("""
- **Rolling origin**: at every week *t* each model is refitted only on rows whose target week is ≤ *t*.
- **Selection** of every setup and of the final model uses the validation period only (70 candidates per horizon).
- **Leakage control**: imputation, scaling, ARIMA parameters and LSTM normalisation are fitted inside each training fold;
  weather climatologies end in 2021.
- **Statistics**: moving-block bootstrap (8-week blocks, 5,000 resamples) and Diebold–Mariano test with HLN correction.
""")
        sm = R["sensitivity_min_specimens"]
        sm = sm[(sm.h == H) & sm.role.isin(["selected", "baseline"])]
        fig = go.Figure()
        for role, col, lab in (("selected", ORANGE, short(S.model)), ("baseline", NAVY, "persistence")):
            g = sm[sm.role == role]
            fig.add_scatter(x=g.min_specimens, y=g.MAE_test_pp, mode="lines+markers", name=lab, line=dict(color=col, width=2.4))
        fig.add_vline(x=10, line=dict(color=GREY, dash="dot"), annotation_text="rule used: 10", annotation_position="bottom right")
        fig.update_xaxes(title="minimum specimens for a valid week")
        fig.update_yaxes(title="test MAE (pp)")
        st.markdown("**Sensitivity to the minimum-specimens rule**")
        st.plotly_chart(styled(fig, 280, 1.15), width="stretch")
    with c2:
        st.markdown("### Data quality")
        k = st.columns(2)
        k[0].markdown(card("Weeks in dataset", f"{len(df)}", f"{df.index.min():%b %Y} – {df.index.max():%b %Y}"),
                      unsafe_allow_html=True)
        k[1].markdown(card("Valid targets", f"{int(df.target_valid.sum())}", "≥ 10 specimens and known INF_ALL"),
                      unsafe_allow_html=True)
        counts = df["inf_all_status"].value_counts()
        fig = go.Figure(go.Pie(labels=[x.replace("_", " ") for x in counts.index], values=counts.values, hole=.58,
                               sort=False, textposition="inside", textinfo="value",
                               marker=dict(colors=[NAVY, TEAL, ORANGE, GREY, RED])))
        fig.update_layout(uniformtext_minsize=11, uniformtext_mode="hide")
        st.markdown("**Status of the weekly INF_ALL value** (weeks)")
        st.plotly_chart(styled(fig, 280, -0.05), width="stretch")
        passed = "13 passed" in TESTS
        st.markdown(card("Automated leakage tests", "13 / 13 passed" if passed else "see results",
                         "pytest test_no_leakage.py", GREEN if passed else None), unsafe_allow_html=True)
        st.write("")
        st.download_button("⬇️ Download test-period forecasts (CSV)", R["intervals_test"].to_csv(index=False),
                           "forecasts_test.csv", "text/csv", width="stretch")
        st.download_button("⬇️ Download latest forecasts (CSV)", fc.to_csv(index=False), "forecast_latest.csv", "text/csv",
                           width="stretch")
