"""Export the whole RespiPredict pipeline into one Excel workbook.

Output: Reports/RespiPredict_Report.xlsx

Sheets:
  Overview          - project card, data sources, pipeline, headline numbers
  Model_Comparison  - MAE / RMSE / R2 per model (live formulas, not pasted numbers)
  Predictions       - 100 held-out weeks: actual vs LSTM / RF / ARIMA + error columns + chart
  Yearly_Summary    - per-season aggregates (SUMIFS/AVERAGEIFS over the modeling sheet) + chart
  Modeling_Dataset  - the 498-week modeling table (train/test flagged)
  WHO_Cleaned       - cleaned WHO FluNet surveillance rows
  Weather_Weekly    - weekly national temperature / humidity (NOAA + Open-Meteo)
  Data_Dictionary   - every column, its unit, source and Arabic description

Every metric in Model_Comparison / Yearly_Summary is written as an Excel formula
over the raw sheets, so the workbook recalculates if the underlying rows change.

Run from the repo root:  python export_excel_report.py
"""
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

OUT_DIR = "Reports"
OUT = os.path.join(OUT_DIR, "RespiPredict_Report.xlsx")
DATA = "Data Set"

FONT = "Arial"
TITLE_FONT = Font(name=FONT, size=16, bold=True, color="FFFFFF")
H1 = Font(name=FONT, size=12, bold=True, color="FFFFFF")
LABEL = Font(name=FONT, size=10, bold=True)
BODY = Font(name=FONT, size=10)
NOTE = Font(name=FONT, size=9, italic=True, color="595959")

HEAD_FILL = PatternFill("solid", fgColor="1F4E79")
BAND_FILL = PatternFill("solid", fgColor="DDEBF7")
GOOD_FILL = PatternFill("solid", fgColor="C6EFCE")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def style_header(ws, row=1, n_cols=None):
    n_cols = n_cols or ws.max_column
    for c in range(1, n_cols + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = H1
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BOX
    ws.row_dimensions[row].height = 28


def autosize(ws, min_w=9, max_w=42):
    for col in range(1, ws.max_column + 1):
        letter = get_column_letter(col)
        longest = 0
        for row in range(1, min(ws.max_row, 400) + 1):
            v = ws.cell(row=row, column=col).value
            if v is not None:
                longest = max(longest, len(str(v)))
        ws.column_dimensions[letter].width = max(min_w, min(max_w, longest + 2))


def dump_df(ws, df, number_formats=None, date_cols=()):
    """Write a DataFrame as a styled, filterable table starting at A1."""
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append(list(row))
    style_header(ws)
    for r in range(2, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = BODY
            cell.border = BOX
    for col_name in date_cols:
        idx = list(df.columns).index(col_name) + 1
        for r in range(2, ws.max_row + 1):
            ws.cell(row=r, column=idx).number_format = "yyyy-mm-dd"
    for col_name, fmt in (number_formats or {}).items():
        if col_name not in df.columns:
            continue
        idx = list(df.columns).index(col_name) + 1
        for r in range(2, ws.max_row + 1):
            ws.cell(row=r, column=idx).number_format = fmt
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
    autosize(ws)


# --------------------------------------------------------------------------
# Load every real artifact the pipeline produced
# --------------------------------------------------------------------------
train = pd.read_csv(f"{DATA}/flu_train_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test = pd.read_csv(f"{DATA}/flu_test_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
train["SPLIT"] = "train"
test["SPLIT"] = "test"
modeling = pd.concat([train, test], ignore_index=True)

who = pd.read_csv(f"{DATA}/saudi_influenza_who_2015_2026_cleaned.csv",
                  parse_dates=["ISO_WEEKSTARTDATE"])
weather = pd.read_csv(f"{DATA}/saudi_weather_weekly.csv")

preds = pd.read_csv(f"{DATA}/lstm_test_predictions.csv", parse_dates=["date"]).rename(
    columns={"predicted_INF_ALL": "LSTM_pred"})
for name, path in (("RF_pred", "rf_test_predictions.csv"),
                   ("ARIMA_pred", "arima_test_predictions.csv")):
    other = pd.read_csv(f"{DATA}/{path}", parse_dates=["date"])
    preds = preds.merge(other[["date", "predicted_INF_ALL"]].rename(
        columns={"predicted_INF_ALL": name}), on="date", how="left")
preds = preds.rename(columns={"actual_INF_ALL": "Actual"}).sort_values("date").reset_index(drop=True)

wb = Workbook()

# --------------------------------------------------------------------------
# Sheet: Predictions (raw values + error helper columns the metrics read)
# --------------------------------------------------------------------------
ws_p = wb.active
ws_p.title = "Predictions"
headers = ["Week (date)", "Actual INF_ALL", "LSTM_pred", "RF_pred", "ARIMA_pred",
           "AbsErr_LSTM", "AbsErr_RF", "AbsErr_ARIMA",
           "SqErr_LSTM", "SqErr_RF", "SqErr_ARIMA"]
ws_p.append(headers)
for row in preds.itertuples(index=False):
    ws_p.append([row.date, row.Actual, row.LSTM_pred, row.RF_pred, row.ARIMA_pred])
n_pred = ws_p.max_row
for r in range(2, n_pred + 1):
    ws_p.cell(row=r, column=6, value=f"=ABS($B{r}-C{r})")
    ws_p.cell(row=r, column=7, value=f"=ABS($B{r}-D{r})")
    ws_p.cell(row=r, column=8, value=f"=ABS($B{r}-E{r})")
    ws_p.cell(row=r, column=9, value=f"=($B{r}-C{r})^2")
    ws_p.cell(row=r, column=10, value=f"=($B{r}-D{r})^2")
    ws_p.cell(row=r, column=11, value=f"=($B{r}-E{r})^2")
style_header(ws_p)
for r in range(2, n_pred + 1):
    for c in range(1, 12):
        cell = ws_p.cell(row=r, column=c)
        cell.font = BODY
        cell.border = BOX
        cell.number_format = "yyyy-mm-dd" if c == 1 else "0.00"
    if r % 2 == 0:
        for c in range(1, 12):
            ws_p.cell(row=r, column=c).fill = BAND_FILL
ws_p.freeze_panes = "B2"
autosize(ws_p)

chart = LineChart()
chart.title = "Held-out weeks: actual vs predicted weekly influenza cases (INF_ALL)"
chart.style = 2
chart.y_axis.title = "Cases per week"
chart.x_axis.title = "Week"
chart.height, chart.width = 10, 30
data_ref = Reference(ws_p, min_col=2, max_col=5, min_row=1, max_row=n_pred)
cats_ref = Reference(ws_p, min_col=1, min_row=2, max_row=n_pred)
chart.add_data(data_ref, titles_from_data=True)
chart.set_categories(cats_ref)
for s in chart.series:
    s.smooth = False
ws_p.add_chart(chart, "M2")

# --------------------------------------------------------------------------
# Sheet: Model_Comparison (all metrics as live formulas over Predictions)
# --------------------------------------------------------------------------
ws_m = wb.create_sheet("Model_Comparison")
ws_m["A1"] = "Model performance on the held-out test weeks  |  أداء النماذج على بيانات الاختبار"
ws_m["A1"].font = TITLE_FONT
ws_m["A1"].fill = HEAD_FILL
ws_m.merge_cells("A1:G1")
ws_m.row_dimensions[1].height = 26

ws_m.append([])
ws_m.append(["Model", "MAE (cases/week)", "RMSE (cases/week)", "R²",
             "Test weeks", "Inputs used", "Notes"])
style_header(ws_m, row=3)

ACT = f"Predictions!$B$2:$B$101"
rows_meta = [
    ("LSTM (1 layer, 32 units, window 8w)", "F", "I",
     "scaled cases, positivity_rate, rsv_surveillance_active",
     "Weather inputs destabilised this small-data LSTM, so they were excluded here."),
    ("Random Forest (300 trees, depth 8)", "G", "J",
     "lags 1/4/8w, roll4, positivity_rate, RSV flag, temp, humidity, week_sin/cos",
     "Best overall; weather features helped slightly (R² 0.9055 → 0.9077)."),
    ("ARIMA(2,1,2) walk-forward", "H", "K",
     "INF_ALL history only (one-step-ahead, re-fit each week)",
     "Univariate statistical baseline required by the methodology chapter."),
]
first_row = 4
for i, (name, abs_col, sq_col, inputs, note) in enumerate(rows_meta):
    r = first_row + i
    ws_m.cell(row=r, column=1, value=name)
    ws_m.cell(row=r, column=2, value=f"=AVERAGE(Predictions!${abs_col}$2:${abs_col}$101)")
    ws_m.cell(row=r, column=3, value=f"=SQRT(AVERAGE(Predictions!${sq_col}$2:${sq_col}$101))")
    ws_m.cell(row=r, column=4,
              value=f"=1-SUM(Predictions!${sq_col}$2:${sq_col}$101)"
                    f"/SUMPRODUCT(({ACT}-AVERAGE({ACT}))^2)")
    ws_m.cell(row=r, column=5, value=f"=COUNT(Predictions!${abs_col}$2:${abs_col}$101)")
    ws_m.cell(row=r, column=6, value=inputs)
    ws_m.cell(row=r, column=7, value=note)

last_row = first_row + len(rows_meta) - 1
for r in range(first_row, last_row + 1):
    for c in range(1, 8):
        cell = ws_m.cell(row=r, column=c)
        cell.font = BODY
        cell.border = BOX
        cell.alignment = Alignment(vertical="center", wrap_text=(c >= 6))
        if c in (2, 3):
            cell.number_format = "0.00"
        if c == 4:
            cell.number_format = "0.0000"

summary_row = last_row + 2
ws_m.cell(row=summary_row, column=1, value="Best model by RMSE").font = LABEL
ws_m.cell(row=summary_row, column=2,
          value=f"=INDEX($A${first_row}:$A${last_row},"
                f"MATCH(MIN($C${first_row}:$C${last_row}),$C${first_row}:$C${last_row},0))").font = BODY
ws_m.cell(row=summary_row + 1, column=1, value="Best R²").font = LABEL
ws_m.cell(row=summary_row + 1, column=2,
          value=f"=MAX($D${first_row}:$D${last_row})").font = BODY
ws_m.cell(row=summary_row + 1, column=2).number_format = "0.0000"
ws_m.cell(row=summary_row + 2, column=1,
          value="Metrics are Excel formulas over the Predictions sheet — edit a prediction there "
                "and every number above recalculates. | كل المقاييس معادلات حية وليست أرقامًا ملصوقة.").font = NOTE
ws_m.merge_cells(start_row=summary_row + 2, start_column=1, end_row=summary_row + 2, end_column=7)
autosize(ws_m)
ws_m.column_dimensions["F"].width = 46
ws_m.column_dimensions["G"].width = 52

# --------------------------------------------------------------------------
# Sheet: Modeling_Dataset
# --------------------------------------------------------------------------
ws_d = wb.create_sheet("Modeling_Dataset")
dump_df(ws_d, modeling,
        number_formats={"positivity_rate": "0.000", "temperature_C": "0.00",
                        "humidity_%": "0.00", "respiratory_cases": "0.0000",
                        "cases_lag1": "0.0000", "cases_lag4": "0.0000",
                        "cases_lag8": "0.0000", "cases_roll4": "0.0000"},
        date_cols=["ISO_WEEKSTARTDATE"])
n_model_rows = ws_d.max_row
year_col = get_column_letter(list(modeling.columns).index("ISO_YEAR") + 1)
inf_col = get_column_letter(list(modeling.columns).index("INF_ALL") + 1)
pos_col = get_column_letter(list(modeling.columns).index("positivity_rate") + 1)
tmp_col = get_column_letter(list(modeling.columns).index("temperature_C") + 1)
hum_col = get_column_letter(list(modeling.columns).index("humidity_%") + 1)

# --------------------------------------------------------------------------
# Sheet: Yearly_Summary (formulas over Modeling_Dataset)
# --------------------------------------------------------------------------
ws_y = wb.create_sheet("Yearly_Summary")
ws_y["A1"] = "Season-by-season summary of the real surveillance signal  |  ملخص سنوي"
ws_y["A1"].font = TITLE_FONT
ws_y["A1"].fill = HEAD_FILL
ws_y.merge_cells("A1:F1")
ws_y.row_dimensions[1].height = 26
ws_y.append([])
ws_y.append(["ISO year", "Weeks reported", "Total influenza cases", "Peak week (cases)",
             "Avg positivity rate", "Avg temperature (°C)"])
style_header(ws_y, row=3)

years = sorted(modeling["ISO_YEAR"].unique())
rng = f"Modeling_Dataset!${year_col}$2:${year_col}${n_model_rows}"
for i, yr in enumerate(years):
    r = 4 + i
    ws_y.cell(row=r, column=1, value=int(yr))
    ws_y.cell(row=r, column=2, value=f"=COUNTIF({rng},$A{r})")
    ws_y.cell(row=r, column=3,
              value=f"=SUMIF({rng},$A{r},Modeling_Dataset!${inf_col}$2:${inf_col}${n_model_rows})")
    # SUMPRODUCT(MAX(...)) rather than MAXIFS: MAXIFS needs Excel 2019+, this works everywhere
    # and needs no array entry.
    ws_y.cell(row=r, column=4,
              value=f"=SUMPRODUCT(MAX(({rng}=$A{r})"
                    f"*Modeling_Dataset!${inf_col}$2:${inf_col}${n_model_rows}))")
    ws_y.cell(row=r, column=5,
              value=f"=AVERAGEIFS(Modeling_Dataset!${pos_col}$2:${pos_col}${n_model_rows},{rng},$A{r})")
    ws_y.cell(row=r, column=6,
              value=f"=AVERAGEIFS(Modeling_Dataset!${tmp_col}$2:${tmp_col}${n_model_rows},{rng},$A{r})")
y_last = 3 + len(years)
for r in range(4, y_last + 1):
    for c in range(1, 7):
        cell = ws_y.cell(row=r, column=c)
        cell.font = BODY
        cell.border = BOX
        if c == 1:
            cell.number_format = "0"
        elif c == 5:
            cell.number_format = "0.000"
        elif c == 6:
            cell.number_format = "0.0"
        else:
            cell.number_format = "#,##0"
ws_y.cell(row=y_last + 2, column=1,
          value="2026 covers only the weeks reported so far; 2020 carries the COVID reporting gap "
                "(3 weeks interpolated). | سنة 2026 جزئية و2020 بها فجوة تبليغ.").font = NOTE
ws_y.merge_cells(start_row=y_last + 2, start_column=1, end_row=y_last + 2, end_column=6)
autosize(ws_y)

bar = BarChart()
bar.type = "col"
bar.title = "Total confirmed influenza cases per ISO year"
bar.y_axis.title = "Cases"
bar.x_axis.title = "ISO year"
bar.height, bar.width = 9, 20
bar.add_data(Reference(ws_y, min_col=3, min_row=3, max_row=y_last), titles_from_data=True)
bar.set_categories(Reference(ws_y, min_col=1, min_row=4, max_row=y_last))
ws_y.add_chart(bar, "H3")

# --------------------------------------------------------------------------
# Raw source sheets
# --------------------------------------------------------------------------
dump_df(wb.create_sheet("WHO_Cleaned"), who, date_cols=["ISO_WEEKSTARTDATE"])
dump_df(wb.create_sheet("Weather_Weekly"), weather,
        number_formats={"temperature_C": "0.00", "humidity_%": "0.00",
                        "n_observations": "#,##0"})

# --------------------------------------------------------------------------
# Sheet: Data_Dictionary
# --------------------------------------------------------------------------
ws_dd = wb.create_sheet("Data_Dictionary")
ws_dd.append(["Column", "Sheet", "Unit / type", "Source", "Description",
              "الوصف بالعربية"])
dictionary = [
    ("ISO_WEEKSTARTDATE", "Modeling_Dataset", "date", "WHO FluNet",
     "Monday that starts the ISO week", "بداية الأسبوع (الاثنين) حسب التقويم الدولي"),
    ("ISO_YEAR / ISO_WEEK", "Modeling_Dataset", "integer", "WHO FluNet",
     "ISO calendar year and week number", "السنة ورقم الأسبوع"),
    ("INF_ALL", "Modeling_Dataset", "count", "WHO FluNet",
     "Target: all influenza-positive specimens that week", "الهدف: إجمالي الحالات الموجبة للإنفلونزا أسبوعيًا"),
    ("INF_A / INF_B", "Modeling_Dataset", "count", "WHO FluNet",
     "Influenza A and B positives", "حالات إنفلونزا A و B"),
    ("RSV", "Modeling_Dataset", "count", "WHO FluNet",
     "RSV positives — real coverage starts ~2022", "حالات الفيروس المخلوي، التغطية الحقيقية من 2022"),
    ("rsv_surveillance_active", "Modeling_Dataset", "0/1 flag", "derived",
     "1 from 2022 onward: pre-2022 zeros are not confirmed true zeros",
     "علم يوضح أن أصفار ما قبل 2022 ليست أصفارًا حقيقية"),
    ("positivity_rate", "Modeling_Dataset", "ratio 0-1", "derived",
     "INF_ALL / SPEC_PROCESSED_NB", "نسبة الإيجابية = الحالات ÷ العينات المفحوصة"),
    ("SPEC_PROCESSED_NB", "Modeling_Dataset", "count", "WHO FluNet",
     "Specimens processed that week", "عدد العينات المعالجة"),
    ("temperature_C", "Modeling_Dataset", "°C", "NOAA ISD + Open-Meteo",
     "Weekly national mean air temperature", "متوسط درجة الحرارة الأسبوعي"),
    ("humidity_%", "Modeling_Dataset", "%", "derived (Magnus-Tetens)",
     "Relative humidity from temperature and dew point", "الرطوبة النسبية المشتقة من نقطة الندى"),
    ("weather_is_filled", "Modeling_Dataset", "0/1 flag", "derived",
     "1 where no station reading existed and the last real week was carried forward",
     "علم يوضح الأسابيع التي لا يوجد بها قراءة جوية حقيقية"),
    ("cases_lag1 / lag4 / lag8", "Modeling_Dataset", "normalised 0-1", "derived",
     "Cases 1, 4 and 8 weeks earlier", "الحالات قبل 1 و4 و8 أسابيع"),
    ("cases_roll4", "Modeling_Dataset", "normalised 0-1", "derived",
     "4-week rolling mean of the target", "المتوسط المتحرك لأربعة أسابيع"),
    ("respiratory_cases", "Modeling_Dataset", "normalised 0-1", "derived",
     "Min-Max scaled INF_ALL (kept for reference; models re-scale on train only)",
     "الهدف بعد التطبيع؛ النماذج تعيد التطبيع على بيانات التدريب فقط"),
    ("SPLIT", "Modeling_Dataset", "train/test", "derived",
     "Chronological 80/20 split — no shuffling, no leakage",
     "تقسيم زمني 80/20 دون خلط لتفادي تسرب البيانات"),
    ("Actual / *_pred", "Predictions", "cases/week", "models",
     "Observed vs predicted weekly cases on the held-out period",
     "القيم الحقيقية مقابل تنبؤات كل نموذج"),
    ("n_observations", "Weather_Weekly", "count", "NOAA ISD",
     "Hourly station readings averaged into that week", "عدد القراءات الساعية في الأسبوع"),
    ("source", "Weather_Weekly", "text", "NOAA / Open-Meteo",
     "Which archive supplied the week", "مصدر بيانات الطقس للأسبوع"),
]
for row in dictionary:
    ws_dd.append(list(row))
style_header(ws_dd)
for r in range(2, ws_dd.max_row + 1):
    for c in range(1, 7):
        cell = ws_dd.cell(row=r, column=c)
        cell.font = BODY
        cell.border = BOX
        cell.alignment = Alignment(vertical="top", wrap_text=(c >= 5))
ws_dd.freeze_panes = "A2"
autosize(ws_dd)
ws_dd.column_dimensions["E"].width = 52
ws_dd.column_dimensions["F"].width = 52

# --------------------------------------------------------------------------
# Sheet: Overview (built last, references the other sheets)
# --------------------------------------------------------------------------
ws_o = wb.create_sheet("Overview", 0)
ws_o["A1"] = ("AI-Powered Predictive Model for Early Detection and Personalized Management "
              "of Seasonal Respiratory Illnesses in Saudi Arabia")
ws_o["A1"].font = TITLE_FONT
ws_o["A1"].fill = HEAD_FILL
ws_o["A1"].alignment = Alignment(vertical="center", wrap_text=True)
ws_o.merge_cells("A1:D1")
ws_o.row_dimensions[1].height = 46

info = [
    ("", ""),
    ("Institution", "Qassim University — College of Computer, Information Technology Dept."),
    ("Supervisor", "Dr. Saleh Albahli"),
    ("Workbook generated by", "export_excel_report.py (run from the repo root)"),
    ("", ""),
    ("DATA SOURCES | مصادر البيانات", ""),
    ("WHO FluNet (Saudi Arabia)", "Weekly influenza/RSV surveillance, 2015–2026 → WHO_Cleaned sheet"),
    ("NOAA ISD hourly archive", "~5.4 GB of station readings aggregated to weekly national means"),
    ("Open-Meteo", "Fills the weather weeks the NOAA archive does not cover"),
    ("", ""),
    ("PIPELINE | مسار المعالجة", ""),
    ("1. clean_data.py", "Drop all-NaN columns, blank counts = 0 detections, fill SPEC_PROCESSED_NB"),
    ("2. clean_weather_data.py", "Drop 999.9 sentinels, derive humidity (Magnus-Tetens), weekly means"),
    ("3. fill_weather_gap_openmeteo.py", "Cover the weeks NOAA stops reporting"),
    ("4. build_modeling_dataset.py", "Continuous weekly calendar, lag/rolling features, 80/20 time split"),
    ("5. train_lstm / train_random_forest / train_arima", "Three models, identical held-out weeks"),
    ("", ""),
    ("HEADLINE NUMBERS | الأرقام الرئيسية", ""),
]
row = 2
for label, value in info:
    ws_o.cell(row=row, column=1, value=label).font = LABEL if label else BODY
    cell = ws_o.cell(row=row, column=2, value=value)
    cell.font = BODY
    cell.alignment = Alignment(wrap_text=True, vertical="top")
    if label.isupper() and label:
        ws_o.cell(row=row, column=1).fill = BAND_FILL
        ws_o.cell(row=row, column=2).fill = BAND_FILL
    row += 1

stats = [
    ("Weeks in the modeling dataset", f"=COUNTA(Modeling_Dataset!$A$2:$A${n_model_rows})", "#,##0"),
    ("Training weeks (2017-01-02 → 2024-08-12)",
     f'=COUNTIF(Modeling_Dataset!${get_column_letter(list(modeling.columns).index("SPLIT") + 1)}$2:'
     f'${get_column_letter(list(modeling.columns).index("SPLIT") + 1)}${n_model_rows},"train")', "#,##0"),
    ("Held-out test weeks (2024-08-19 → 2026-07-13)",
     f'=COUNTIF(Modeling_Dataset!${get_column_letter(list(modeling.columns).index("SPLIT") + 1)}$2:'
     f'${get_column_letter(list(modeling.columns).index("SPLIT") + 1)}${n_model_rows},"test")', "#,##0"),
    ("Total confirmed influenza cases in the series",
     f"=SUM(Modeling_Dataset!${inf_col}$2:${inf_col}${n_model_rows})", "#,##0"),
    ("Peak week (cases)", f"=MAX(Modeling_Dataset!${inf_col}$2:${inf_col}${n_model_rows})", "#,##0"),
    ("Mean weekly temperature (°C)",
     f"=AVERAGE(Modeling_Dataset!${tmp_col}$2:${tmp_col}${n_model_rows})", "0.0"),
    ("Mean weekly humidity (%)",
     f"=AVERAGE(Modeling_Dataset!${hum_col}$2:${hum_col}${n_model_rows})", "0.0"),
    ("Best model (lowest RMSE)", f"=Model_Comparison!$B${summary_row}", "General"),
    ("Best R²", f"=Model_Comparison!$B${summary_row + 1}", "0.0000"),
    ("Random Forest MAE (cases/week)", f"=Model_Comparison!$B${first_row + 1}", "0.00"),
]
for label, formula, fmt in stats:
    ws_o.cell(row=row, column=1, value=label).font = LABEL
    cell = ws_o.cell(row=row, column=2, value=formula)
    cell.font = BODY
    cell.number_format = fmt
    cell.fill = GOOD_FILL
    row += 1

row += 1
ws_o.cell(row=row, column=1,
          value="Real data only: nothing in this workbook is fabricated. The three weeks missing "
                "during the 2020 COVID reporting gap are linearly interpolated from real "
                "neighbours, and weather weeks with no station coverage are flagged by "
                "weather_is_filled. | بيانات حقيقية فقط، وكل قيمة مُقدَّرة مُعلَّمة بوضوح.").font = NOTE
ws_o.merge_cells(start_row=row, start_column=1, end_row=row, end_column=4)
ws_o.column_dimensions["A"].width = 44
ws_o.column_dimensions["B"].width = 78
ws_o.sheet_view.showGridLines = False

os.makedirs(OUT_DIR, exist_ok=True)
wb.save(OUT)
print(f"Saved: {OUT}")
print(f"Sheets: {', '.join(wb.sheetnames)}")
print(f"Modeling rows: {n_model_rows - 1} | prediction weeks: {n_pred - 1} | "
      f"WHO rows: {len(who)} | weather rows: {len(weather)}")
