"""Before/after statistics: v1 cleaned data vs dataset v2. Run from the repo root:
    python experiments/positivity_rate/compare_v1_v2.py
Writes experiments/positivity_rate/results/before_after_v1_v2.csv"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "Data Set"
v1 = pd.read_csv(DS / "saudi_influenza_who_2015_2026_cleaned.csv")
m1 = pd.concat([pd.read_csv(DS / "flu_train_real.csv"), pd.read_csv(DS / "flu_test_real.csv")])
v2 = pd.read_csv(DS / "v2" / "flu_weekly_v2.csv")
v1_17 = v1[v1["ISO_YEAR"] >= 2017]

rf = pd.read_csv(DS / "rf_test_predictions.csv")
a, p = rf["actual_INF_ALL"], rf["predicted_INF_ALL"]
r2 = lambda y, f: 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()  # noqa: E731
naive = a.shift(1)
ok = naive.notna()

rows = [
    ("weeks with INF_ALL = 0", int((m1["INF_ALL"] == 0).sum()), int((v2["INF_ALL"] == 0).sum())),
    ("zeros that were really unknown or interpolated", int((m1["INF_ALL"] == 0).sum() - v2["inf_all_zero_inferred"].sum()), 0),
    ("weeks flagged inf_all_zero_inferred", 0, int(v2["inf_all_zero_inferred"].sum())),
    ("weeks used as training/evaluation target", len(m1), int(v2["target_valid"].sum())),
    ("structural zeros in AH1 (2017+)", int((v1_17["AH1"] == 0).sum()), "not used"),
    ("structural zeros in AH3 (2017+)", int((v1_17["AH3"] == 0).sum()), "not used"),
    ("structural zeros in BVIC_NODEL (2017+)", int((v1_17["BVIC_NODEL"] == 0).sum()), "not used"),
    ("structural zeros in RSV (2017+)", int((v1_17["RSV"] == 0).sum()), "flagged by rsv_reported"),
    ("leakage sources", 8, 0),
    ("v1 Random Forest R2 on v1 test", round(r2(a, p), 3), "n/a (target changed)"),
    ("repeat-last-week R2 on the same v1 test", round(r2(a[ok], naive[ok]), 3), "n/a"),
]
out = pd.DataFrame(rows, columns=["metric", "v1", "v2"])
out.to_csv(Path(__file__).resolve().parent / "results" / "before_after_v1_v2.csv", index=False)
print(out.to_string(index=False))
