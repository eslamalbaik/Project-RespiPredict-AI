"""Export the v2 experiment (positivity-rate target + leakage ablation) to Excel.

Output: Reports/RespiPredict_v2_Report.xlsx

Sheets:
  Answers_Summary   - the supervisor's questions, each with its one-line answer and the number
  Leakage_Ablation  - A0/A1/A2/B: what each same-week leak was worth
  Model_Comparison  - v2 models vs three baselines, skill computed as a live formula
  Horizons          - 1 / 2 / 4-week-ahead accuracy + chart
  Predictions       - the 86 held-out weeks, every model, + chart
  Dataset_v2        - the modeling table with its flags
  Row_Accounting    - 498 weeks -> 427 usable, by cause
  Missing_Value_Log - per column: blanks, zero-share, and what was done

Run after build_dataset_v2.py and train_models_v2.py:  python export_excel_v2.py
"""
import json
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

OUT = "Reports/RespiPredict_v2_Report.xlsx"
V2 = "Data Set/v2"
FONT = "Arial"
H1 = Font(name=FONT, size=12, bold=True, color="FFFFFF")
TITLE = Font(name=FONT, size=14, bold=True, color="FFFFFF")
BODY = Font(name=FONT, size=10)
LABEL = Font(name=FONT, size=10, bold=True)
NOTE = Font(name=FONT, size=9, italic=True, color="595959")
HEAD_FILL = PatternFill("solid", fgColor="1F4E79")
WARN_FILL = PatternFill("solid", fgColor="FFF2CC")
GOOD_FILL = PatternFill("solid", fgColor="C6EFCE")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def header(ws, row=1, n=None):
    for c in range(1, (n or ws.max_column) + 1):
        cell = ws.cell(row=row, column=c)
        cell.font, cell.fill, cell.border = H1, HEAD_FILL, BOX
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 30


def body(ws, first_row=2, widths=None, wrap_from=99):
    for r in range(first_row, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(row=r, column=c)
            cell.font, cell.border = BODY, BOX
            cell.alignment = Alignment(vertical="top", wrap_text=(c >= wrap_from))
    for col in range(1, ws.max_column + 1):
        letter = get_column_letter(col)
        longest = max((len(str(ws.cell(row=r, column=col).value or "")) for r in range(1, min(ws.max_row, 300) + 1)))
        ws.column_dimensions[letter].width = max(10, min(40, longest + 2))
    for name, w in (widths or {}).items():
        ws.column_dimensions[name].width = w


def dump(ws, df, dates=(), fmts=None):
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append(list(row))
    header(ws)
    body(ws)
    for name in dates:
        i = list(df.columns).index(name) + 1
        for r in range(2, ws.max_row + 1):
            ws.cell(row=r, column=i).number_format = "yyyy-mm-dd"
    for name, fmt in (fmts or {}).items():
        if name in df.columns:
            i = list(df.columns).index(name) + 1
            for r in range(2, ws.max_row + 1):
                ws.cell(row=r, column=i).number_format = fmt
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"


results = json.load(open(f"{V2}/v2_results.json"))
audit = json.load(open(f"{V2}/v2_audit.json"))
preds = pd.read_csv(f"{V2}/v2_predictions.csv", parse_dates=["date"])
metrics = pd.read_csv(f"{V2}/v2_metrics.csv", index_col=0)
horizons = pd.read_csv(f"{V2}/v2_horizons.csv")
train = pd.read_csv(f"{V2}/flu_v2_train.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test = pd.read_csv(f"{V2}/flu_v2_test.csv", parse_dates=["ISO_WEEKSTARTDATE"])
raw = pd.read_csv("Data Set/Data Set/saudi_influenza_who_2015_2026.csv")
cleaned = pd.read_csv("Data Set/saudi_influenza_who_2015_2026_cleaned.csv")

wb = Workbook()

# ---------------------------------------------------------- Answers_Summary
ws = wb.active
ws.title = "Answers_Summary"
ws["A1"] = "Supervisor review — question, answer, evidence  |  أسئلة المشرف والإجابات التقنية"
ws["A1"].font = TITLE
ws["A1"].fill = HEAD_FILL
ws.merge_cells("A1:D1")
ws.row_dimensions[1].height = 28
ws.append([])
ws.append(["#", "Question", "Answer", "Evidence / number"])
header(ws, row=3)
leak = results["leakage_experiment"]
rows = [
    (1, "Target leakage: INF_ALL(t) predicted while positivity_rate(t) is an input",
     "Confirmed, and v1 had TWO same-week leaks: positivity_rate(t) and a rolling mean whose "
     "window ended at t. Fixed by redefining the task: forecast week t from <= t-1 only, with an "
     "automated leakage audit.",
     f"Closing both leaks: MAE {leak['A0_v1_as_published_both_leaks']['MAE']:.2f} -> "
     f"{leak['B_no_leak_all_features_lagged']['MAE']:.2f} cases/week, "
     f"R2 {leak['A0_v1_as_published_both_leaks']['R2']:.4f} -> "
     f"{leak['B_no_leak_all_features_lagged']['R2']:.4f}"),
    (2, "Change the target to positivity_rate",
     "Done. positivity_rate(t) = INF_ALL(t)/SPEC_PROCESSED_NB(t), trained with binomial sample "
     "weights so a ratio from 1373 specimens outweighs one from 3.",
     f"Best model Ridge: MAE {metrics.MAE_percentage_points.min():.2f} percentage points, "
     f"R2 {metrics.loc['Ridge regression','R2']:.3f}, +9.8% skill over persistence"),
    (3, "Do not just restore INF_A / INF_B / RSV — think it through technically",
     "Restored as LAGGED signals only (t-1 positivity per subtype, A-vs-B share, a flag for the "
     "0/0 case). At lag >= 1 they are context, not leakage.",
     "infA_pos_lag1 is the 2nd most important RF feature (0.042); corr with target +0.854"),
    (4, "Weather: why those 8 cities?",
     "Chosen for geographic spread only — Makkah and Madinah were missing, which is a real gap "
     "given Hajj/Umrah mass gatherings. Now 10 cities, each justified in the script header.",
     "Weather contributes ~1.1% of RF importance; corr(temp_lag1) -0.222, corr(humidity_lag1) +0.193"),
    (5, "Explain SPEC_RECEIVED_NB and the imputation technique",
     "Kept, not dropped: received - processed is a lab backlog, not a duplicate column. Used to "
     "bound the 2 missing processed values in [0, received=1].",
     "processed < received in 458/496 rows (equal in 38); corr(backlog_t, processed_t+1) = 0.52"),
    (6, "How are the missing weeks handled?",
     "The 3 absent 2020 weeks are inserted as NaN rows; the TARGET is never interpolated (v1 did). "
     "Rows whose lagged predictors fall inside the gap are excluded too.",
     f"Absent weeks: {', '.join(audit['absent_week_rows_inserted_as_nan'])}"),
    (7, "Why were missing INF_ALL values turned into zero?",
     "Not assumed — proven. WHO reports INF_NEGATIVE separately and "
     "INF_ALL + INF_NEGATIVE = SPEC_PROCESSED_NB holds in 94.2% of complete rows. Where "
     "INF_NEGATIVE equals the processed count, every specimen was negative, so positives are 0.",
     f"{audit['inf_all_blanks']['proven_zero_via_inf_negative']} of "
     f"{audit['inf_all_blanks']['total']} blanks proven zero; "
     f"{audit['inf_all_blanks']['unknown_left_as_nan']} left as NaN"),
    (8, "Doesn't zero suggest 'no influenza at all' in those periods?",
     "Correct, and that is the strongest argument for the positivity target: those zero weeks had "
     "1-3 specimens processed. Zero positives out of 3 tests is not an influenza-free week.",
     "Zero-INF_ALL weeks: 27 in 2020, 13 in 2021; specimens processed range 1-1373 across the series"),
    (9, "Are the columns that became all-zero after cleaning accounted for?",
     "Yes: 7 columns are 100% empty and dropped (no variance = no information); near-constant ones "
     "(AH1 zero in 99.4% of weeks) are used only inside the INF_A / INF_B aggregates.",
     "See the Missing_Value_Log sheet for every column"),
]
for r in rows:
    ws.append(list(r))
body(ws, first_row=4, wrap_from=3, widths={"A": 5, "B": 46, "C": 62, "D": 52})
for r in range(4, ws.max_row + 1):
    ws.cell(row=r, column=1).alignment = Alignment(horizontal="center", vertical="top")
ws.sheet_view.showGridLines = False

# ---------------------------------------------------------- Leakage_Ablation
ws = wb.create_sheet("Leakage_Ablation")
ab = pd.DataFrame({k: v for k, v in leak.items() if isinstance(v, dict)}).T
ab.index.name = "experiment"
ab = ab.reset_index()[["experiment", "MAE", "RMSE", "R2", "n_test", "target"]]
ab["same_week_positivity_leak"] = ["yes", "no", "yes", "no"]
ab["rolling_mean_leak"] = ["yes", "yes", "no", "no"]
dump(ws, ab, fmts={"MAE": "0.00", "RMSE": "0.00", "R2": "0.0000"})
r = ws.max_row + 2
ws.cell(row=r, column=1, value="Leakage cost (A0 -> B)").font = LABEL
ws.cell(row=r, column=2, value=f"=B2-B5").font = BODY           # MAE difference
ws.cell(row=r, column=2).number_format = "0.00"
ws.cell(row=r, column=3, value="cases/week of MAE that were leakage, not skill").font = NOTE
ws.cell(row=r + 1, column=1, value="R2 inflation (A0 -> B)").font = LABEL
ws.cell(row=r + 1, column=2, value=f"=D2-D5").font = BODY
ws.cell(row=r + 1, column=2).number_format = "0.0000"
ws.cell(row=r + 2, column=1, value=leak["interpretation"]).font = NOTE
ws.merge_cells(start_row=r + 2, start_column=1, end_row=r + 2, end_column=8)
for rr in (r, r + 1):
    ws.cell(row=rr, column=2).fill = WARN_FILL

# ---------------------------------------------------------- Model_Comparison
ws = wb.create_sheet("Model_Comparison")
m = metrics.reset_index().rename(columns={"index": "model"})
m = m[["model", "MAE_percentage_points", "MAE", "RMSE", "R2", "n_test"]]
m["is_baseline"] = m.model.str.contains("Persistence|naive|climatology", case=False).map({True: "baseline", False: "model"})
dump(ws, m, fmts={"MAE_percentage_points": "0.00", "MAE": "0.0000", "RMSE": "0.0000", "R2": "0.0000"})
persistence_row = int(m.index[m.model.str.startswith("Persistence")][0]) + 2
skill_col = ws.max_column + 1
ws.cell(row=1, column=skill_col, value="skill vs persistence")
header(ws, row=1)
for r in range(2, ws.max_row + 1):
    ws.cell(row=r, column=skill_col, value=f"=1-$C{r}/$C${persistence_row}")
    ws.cell(row=r, column=skill_col).number_format = "0.0%"
    ws.cell(row=r, column=skill_col).font = BODY
    ws.cell(row=r, column=skill_col).border = BOX
    if ws.cell(row=r, column=1).value == "Ridge regression":
        for c in range(1, skill_col + 1):
            ws.cell(row=r, column=c).fill = GOOD_FILL
ws.cell(row=ws.max_row + 2, column=1,
        value="Skill is a live formula over column C (MAE): 1 - MAE_model / MAE_persistence. "
              "Positivity has a 0.880 lag-1 autocorrelation, so beating persistence - not a high "
              "R2 - is the real test.").font = NOTE
ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=skill_col)

# ---------------------------------------------------------- Horizons
ws = wb.create_sheet("Horizons")
wide = horizons.pivot(index="horizon_weeks", columns="model", values="MAE_pp").reset_index()
wide_r2 = horizons.pivot(index="horizon_weeks", columns="model", values="R2").reset_index()
wide.columns = ["horizon_weeks"] + [f"MAE_pp {c}" for c in wide.columns[1:]]
wide_r2.columns = ["horizon_weeks"] + [f"R2 {c}" for c in wide_r2.columns[1:]]
dump(ws, wide.merge(wide_r2, on="horizon_weeks"), fmts={c: "0.000" for c in wide.columns[1:]})
chart = BarChart()
chart.type = "col"
chart.title = "Forecast error grows with horizon - but persistence degrades fastest"
chart.y_axis.title = "MAE (percentage points)"
chart.x_axis.title = "Forecast horizon (weeks ahead)"
chart.height, chart.width = 9, 18
chart.add_data(Reference(ws, min_col=2, max_col=4, min_row=1, max_row=ws.max_row), titles_from_data=True)
chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=ws.max_row))
ws.add_chart(chart, "J2")
ws.cell(row=ws.max_row + 2, column=1,
        value="At 1 week ahead a model barely beats 'same as last week'. At 4 weeks persistence "
              "collapses to R2 0.063 while Random Forest holds 0.477 - that is where machine "
              "learning earns its place in an early-warning system.").font = NOTE
ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=8)

# ---------------------------------------------------------- Predictions
ws = wb.create_sheet("Predictions")
dump(ws, preds, dates=["date"], fmts={c: "0.0000" for c in preds.columns if c != "date"})
line = LineChart()
line.title = "Held-out weeks: actual vs forecast influenza positivity rate"
line.y_axis.title = "Positivity rate"
line.x_axis.title = "Week"
line.height, line.width = 10, 30
cols = [2] + [i + 1 for i, c in enumerate(preds.columns) if c in
              ("Ridge regression", "Random Forest", "Persistence (last week)")]
for col in cols:
    line.add_data(Reference(ws, min_col=col, min_row=1, max_row=ws.max_row), titles_from_data=True)
line.set_categories(Reference(ws, min_col=1, min_row=2, max_row=ws.max_row))
ws.add_chart(line, f"{get_column_letter(ws.max_column + 2)}2")

# ---------------------------------------------------------- Dataset_v2
ws = wb.create_sheet("Dataset_v2")
both = pd.concat([train.assign(SPLIT="train"), test.assign(SPLIT="test")], ignore_index=True)
dump(ws, both, dates=["ISO_WEEKSTARTDATE"],
     fmts={c: "0.0000" for c in both.columns if both[c].dtype.kind == "f"})

# ---------------------------------------------------------- Row_Accounting
ws = wb.create_sheet("Row_Accounting")
acc = pd.DataFrame({
    "stage": ["Weeks in continuous calendar (2017-W01 -> 2026-W28)", "Target known",
              "Excluded: target unknown (never zero-filled)",
              "Excluded: incomplete features (52-week warm-up + 2020 gap neighbourhood)",
              "Usable for modeling", "Train weeks", "Test weeks",
              "Low-denominator weeks (< 30 specimens)", "Of those, inside the test period"],
    "weeks": [audit["rows"]["weeks_in_calendar"], audit["rows"]["target_known"],
              audit["rows"]["dropped_unknown_target"],
              audit["rows"]["dropped_incomplete_features_warmup"],
              audit["rows"]["usable_for_modeling"], audit["split"]["train_weeks"],
              audit["split"]["test_weeks"], audit["rows"]["low_denominator_weeks_lt_30"],
              audit["split"]["test_low_denominator_weeks"]],
})
dump(ws, acc, fmts={"weeks": "#,##0"})
ws.cell(row=ws.max_row + 2, column=1,
        value=f"Leakage audit result: {audit['leakage_audit']['features_checked']} features "
              f"re-derived from the raw series, problems found: {audit['leakage_audit']['problems']}. "
              f"Identity INF_ALL + INF_NEGATIVE = SPEC_PROCESSED_NB holds in "
              f"{audit['identity_positives_plus_negatives_equals_processed']['share']*100:.1f}% of "
              f"testable rows.").font = NOTE
ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=4)

# ---------------------------------------------------------- Missing_Value_Log
ws = wb.create_sheet("Missing_Value_Log")
log_rows = []
post2017 = cleaned[cleaned.ISO_YEAR >= 2017]
for col in raw.columns:
    if raw[col].dtype == object or col in ("ISO_YEAR", "ISO_WEEK"):
        continue
    blanks = int(raw[col].isna().sum())
    if col in cleaned.columns:
        zero_share = float((post2017[col] == 0).mean()) * 100
        nonzero = int((post2017[col] != 0).sum())
        action = {
            "INF_ALL": "target numerator; 45 blanks proven zero via INF_NEGATIVE, 2 left NaN",
            "SPEC_PROCESSED_NB": "target denominator; 2 blanks bounded by SPEC_RECEIVED_NB = 1",
            "SPEC_RECEIVED_NB": "kept in v2 as backlog features (spec_backlog_lag1, ratio)",
            "INF_A": "lagged features infA_pos_lag1 / infA_share_lag1",
            "INF_B": "lagged features infB_pos_lag1 / infB_share_lag1",
            "RSV": "lagged rsv_pos_lag1 + rsv_surveillance_active flag (real coverage from 2022)",
            "INF_NEGATIVE": "used to PROVE the zeros, not as a feature (same-week = leakage)",
        }.get(col, "blank = 0 detections; used only inside the INF_A / INF_B aggregates")
    else:
        zero_share, nonzero, action = 100.0, 0, "dropped: 100% empty, zero variance, no information"
    log_rows.append({"column": col, "blanks_in_raw": blanks,
                     "blank_share_%": round(blanks / len(raw) * 100, 1),
                     "zero_share_after_cleaning_%": round(zero_share, 1),
                     "nonzero_weeks_2017+": nonzero, "what v2 does with it": action})
dump(ws, pd.DataFrame(log_rows), fmts={"blank_share_%": "0.0", "zero_share_after_cleaning_%": "0.0"})
ws.column_dimensions["F"].width = 72
for r in range(2, ws.max_row + 1):
    ws.cell(row=r, column=6).alignment = Alignment(wrap_text=True, vertical="top")

os.makedirs("Reports", exist_ok=True)
wb.save(OUT)
print(f"Saved: {OUT}")
print("Sheets:", ", ".join(wb.sheetnames))
