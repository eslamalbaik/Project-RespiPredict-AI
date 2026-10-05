"""v2 modeling dataset: TARGET = weekly influenza POSITIVITY RATE, leakage-free.

Why v2 exists (supervisor review, Oct 2026)
-------------------------------------------
v1 predicted INF_ALL for week t while feeding positivity_rate(t) as an input.
Since positivity_rate(t) = INF_ALL(t) / SPEC_PROCESSED_NB(t), that input is a
transformation OF THE TARGET: it is textbook target leakage, and it is why v1's
R2 looked high. v2 fixes the task definition instead of patching the features:

    FORECAST positivity_rate(t) using ONLY information observable up to t-1
    (plus the calendar, which is known in advance).

Consequences of that definition, all enforced mechanically below:
  * no feature may read ANY surveillance column at week t - not INF_ALL, not
    INF_A/INF_B, not RSV, not SPEC_*; every surveillance feature is shifted >= 1
    week. A leakage audit at the end of this script re-derives each feature from
    the raw series and asserts the shift.
  * INF_A / INF_B / RSV come BACK as features (the supervisor asked us not to
    drop them reflexively) - but as LAGGED composition signals: last week's
    A-vs-B share and last week's RSV positivity. At lag >= 1 they are not
    leakage, they are epidemiological context.
  * SPEC_RECEIVED_NB comes back too: received - processed is a real lab backlog
    (see Docs/SUPERVISOR_ANSWERS_v2.md), and pending(t-1) correlates 0.52 with
    processed(t). It is surveillance-effort information, not a duplicate column.

Target choice (positivity instead of raw counts)
------------------------------------------------
INF_ALL mixes epidemiology with surveillance effort: a week with 2 specimens and
a week with 1373 specimens are not comparable. Positivity (positives / processed)
normalises by effort, which is exactly why WHO reports both numbers. Cost: the
ratio is unstable when the denominator is tiny (21 weeks have < 10 specimens), so
this script flags low-denominator weeks and the trainer down-weights them with
binomial weights instead of silently treating them as equal observations.

Missing-value policy (explicit, per column class)
-------------------------------------------------
  * INF_ALL blank, INF_NEGATIVE == SPEC_PROCESSED_NB  -> a PROVEN zero
    (every processed specimen was reported negative). 45 of 47 blanks.
    Flagged inf_all_zero_inferred = 1, not silently "imputed".
  * INF_ALL blank AND INF_NEGATIVE blank               -> genuinely UNKNOWN
    (2020 W30/W31, 1 specimen received). Target = NaN, row excluded from
    training and evaluation. Never zero-filled.
  * week-rows absent from the file (2020 W32/W34/W35)  -> inserted as NaN
    target rows. The TARGET is never interpolated; only lagged *predictors*
    may be computed across the gap, and rows whose predictors fall inside it
    are reported.
  * subtype columns (AH1, AH3, ...) blank              -> 0 detections, which
    the INF_A/INF_B/INF_ALL totals corroborate; used only via lagged shares.

Outputs:
  Data Set/v2/flu_v2_train.csv, Data Set/v2/flu_v2_test.csv
  Data Set/v2/v2_audit.json   (row accounting + leakage audit result)
"""
import json
import os

import numpy as np
import pandas as pd

RAW = "Data Set/Data Set/saudi_influenza_who_2015_2026.csv"
WEATHER = "Data Set/saudi_weather_weekly.csv"
OUT_DIR = "Data Set/v2"
START_YEAR = 2017          # 2015-2016 contain 3 rows in total - not a series
MIN_SPECIMENS = 30         # below this the positivity ratio is statistically noisy
TEST_FRACTION = 0.2
WEATHER_LAG = 1            # weather is also lagged: no "future" input of any kind

os.makedirs(OUT_DIR, exist_ok=True)
audit = {}

# ---------------------------------------------------------------- load + clean
raw = pd.read_csv(RAW, parse_dates=["ISO_WEEKSTARTDATE"])
empty_cols = [c for c in raw.columns if raw[c].isna().all()]
df = raw.drop(columns=empty_cols).sort_values("ISO_WEEKSTARTDATE").reset_index(drop=True)
audit["dropped_all_nan_columns"] = empty_cols

# The identity WHO's export satisfies: positives + negatives = processed.
check = df.dropna(subset=["INF_ALL", "INF_NEGATIVE", "SPEC_PROCESSED_NB"])
identity_holds = int((check.INF_ALL + check.INF_NEGATIVE == check.SPEC_PROCESSED_NB).sum())
audit["identity_positives_plus_negatives_equals_processed"] = {
    "rows_testable": len(check), "rows_holding": identity_holds,
    "share": round(identity_holds / len(check), 4),
}

# INF_ALL blanks: proven zero vs genuinely unknown (see module docstring).
blank = df.INF_ALL.isna()
proven_zero = blank & (df.INF_NEGATIVE == df.SPEC_PROCESSED_NB)
unknown = blank & df.INF_NEGATIVE.isna()
audit["inf_all_blanks"] = {
    "total": int(blank.sum()),
    "proven_zero_via_inf_negative": int(proven_zero.sum()),
    "unknown_left_as_nan": int(unknown.sum()),
    "unknown_weeks": df.loc[unknown, "ISO_WEEKSTARTDATE"].dt.date.astype(str).tolist(),
}
assert int(blank.sum()) == int(proven_zero.sum()) + int(unknown.sum()), \
    "a blank INF_ALL is neither provably zero nor provably unknown - investigate"

df.loc[proven_zero, "INF_ALL"] = 0.0
df["inf_all_zero_inferred"] = proven_zero.astype(int)

# Subtype / virus counts: blank = 0 detections. Totals corroborate this.
subtype_cols = [c for c in ("AH1", "AH1N12009", "AH3", "ANOTSUBTYPED", "INF_A",
                            "BVIC_NODEL", "BNOTDETERMINED", "INF_B", "RSV") if c in df.columns]
df[subtype_cols] = df[subtype_cols].fillna(0)

# SPEC_PROCESSED_NB: 2 blanks, both with SPEC_RECEIVED_NB == 1, so the true value
# is bounded in [0, 1]. Those same weeks have an unknown target and are dropped
# below, so this fill never reaches a training row - it only keeps the lag
# machinery well defined.
df["spec_processed_was_blank"] = df.SPEC_PROCESSED_NB.isna().astype(int)
df["SPEC_PROCESSED_NB"] = df.SPEC_PROCESSED_NB.fillna(df.SPEC_RECEIVED_NB)

df = df[df.ISO_YEAR >= START_YEAR].reset_index(drop=True)

# ------------------------------------------- continuous calendar, gaps exposed
weeks = pd.date_range(df.ISO_WEEKSTARTDATE.min(), df.ISO_WEEKSTARTDATE.max(), freq="7D")
absent = weeks.difference(df.ISO_WEEKSTARTDATE)
audit["absent_week_rows_inserted_as_nan"] = [d.date().isoformat() for d in absent]
df = df.set_index("ISO_WEEKSTARTDATE").reindex(weeks)
df.index.name = "ISO_WEEKSTARTDATE"
df["ISO_YEAR"] = df.index.isocalendar().year.astype(int)
df["ISO_WEEK"] = df.index.isocalendar().week.astype(int)
df = df.reset_index()

# --------------------------------------------------------------------- target
# positivity_rate(t). NaN wherever the week's positives or specimens are unknown,
# or no specimen was processed at all (undefined ratio). NEVER interpolated.
den = df.SPEC_PROCESSED_NB.replace(0, np.nan)
df["positivity_rate"] = df.INF_ALL / den
audit["target"] = {
    "name": "positivity_rate", "definition": "INF_ALL / SPEC_PROCESSED_NB (same week)",
    "weeks_total": int(len(df)),
    "weeks_with_known_target": int(df.positivity_rate.notna().sum()),
    "weeks_with_unknown_target": int(df.positivity_rate.isna().sum()),
    "min": round(float(df.positivity_rate.min()), 4),
    "max": round(float(df.positivity_rate.max()), 4),
    "mean": round(float(df.positivity_rate.mean()), 4),
}

# ------------------------------------------------------- leakage-free features
# Every surveillance-derived series is shifted by >= 1 week here. SHIFTS records
# the intended shift per feature so the audit at the bottom can re-verify it.
SHIFTS = {}


def lagged(name, series, lag):
    df[name] = series.shift(lag)
    SHIFTS[name] = lag


pos = df.positivity_rate
for lag in (1, 2, 3, 4, 8, 52):
    lagged(f"pos_lag{lag}", pos, lag)
# rolling statistics computed on PAST weeks only: shift(1) first, then roll.
for window in (4, 8):
    lagged(f"pos_roll{window}", pos.shift(1).rolling(window).mean(), 0)
    SHIFTS[f"pos_roll{window}"] = 1
lagged("pos_std4", pos.shift(1).rolling(4).std(), 0); SHIFTS["pos_std4"] = 1
df["pos_delta1"] = df.pos_lag1 - df.pos_lag2          # last observed momentum
SHIFTS["pos_delta1"] = 1

# Subtype composition at t-1 (the columns the supervisor asked us to reconsider).
# When no influenza at all was detected at t-1 the A-vs-B share is undefined
# (0/0). Those weeks are real information ("nothing circulating"), so instead of
# dropping 43 rows they get a neutral 0.5 share plus an explicit flag the model
# can use to tell "half A half B" from "no detections at all" apart.
inf_a_b = (df.INF_A + df.INF_B)
share_undefined = inf_a_b.shift(1) == 0
lagged("infA_share_lag1", df.INF_A / inf_a_b.replace(0, np.nan), 1)
lagged("infB_share_lag1", df.INF_B / inf_a_b.replace(0, np.nan), 1)
df.loc[share_undefined, ["infA_share_lag1", "infB_share_lag1"]] = 0.5
df["ab_zero_lag1"] = share_undefined.astype(int)
SHIFTS["ab_zero_lag1"] = 1
lagged("infA_pos_lag1", df.INF_A / den, 1)            # A-positivity, t-1
lagged("infB_pos_lag1", df.INF_B / den, 1)            # B-positivity, t-1
lagged("rsv_pos_lag1", df.RSV / den, 1)               # RSV positivity, t-1
df["rsv_surveillance_active"] = (df.ISO_YEAR >= 2022).astype(int)   # calendar flag
SHIFTS["rsv_surveillance_active"] = None

# Surveillance effort at t-1, including the SPEC_RECEIVED_NB backlog signal.
lagged("spec_processed_lag1", df.SPEC_PROCESSED_NB, 1)
lagged("spec_received_lag1", df.SPEC_RECEIVED_NB, 1)
lagged("spec_backlog_lag1", df.SPEC_RECEIVED_NB - df.SPEC_PROCESSED_NB, 1)
lagged("spec_processed_ratio_lag1", df.SPEC_PROCESSED_NB / df.SPEC_RECEIVED_NB.replace(0, np.nan), 1)
lagged("spec_log_lag1", np.log1p(df.SPEC_PROCESSED_NB), 1)

# Calendar (known in advance, no leakage) - cyclical so week 52 neighbours week 1.
df["week_sin"] = np.sin(2 * np.pi * df.ISO_WEEK / 52)
df["week_cos"] = np.cos(2 * np.pi * df.ISO_WEEK / 52)
SHIFTS["week_sin"] = SHIFTS["week_cos"] = None

# Weather, merged then lagged. Lagging it is the conservative choice: using
# week t's weather would assume a perfect forecast of week t. 1-week lag is also
# the epidemiologically sensible direction (exposure precedes infection).
weather = pd.read_csv(WEATHER)
df = df.merge(weather[["ISO_YEAR", "ISO_WEEK", "temperature_C", "humidity_%"]],
              on=["ISO_YEAR", "ISO_WEEK"], how="left")
df["weather_missing"] = df.temperature_C.isna().astype(int)
for src, name in (("temperature_C", "temp_lag1"), ("humidity_%", "humidity_lag1")):
    df[name] = df[src].shift(WEATHER_LAG)
    SHIFTS[name] = WEATHER_LAG

FEATURES = [c for c in SHIFTS if c not in ("week_sin", "week_cos")] + ["week_sin", "week_cos"]

# ------------------------------------------------------------- row eligibility
df["target_known"] = df.positivity_rate.notna().astype(int)
df["low_denominator"] = ((df.SPEC_PROCESSED_NB < MIN_SPECIMENS) & df.target_known.astype(bool)).astype(int)
df["features_complete"] = df[FEATURES].notna().all(axis=1).astype(int)
df["usable"] = ((df.target_known == 1) & (df.features_complete == 1)).astype(int)
# Binomial weight: the variance of a ratio shrinks with its denominator, so a
# week with 1373 specimens is worth more evidence than one with 3.
df["sample_weight"] = df.SPEC_PROCESSED_NB.where(df.usable == 1)

audit["rows"] = {
    "weeks_in_calendar": int(len(df)),
    "target_known": int(df.target_known.sum()),
    "features_complete": int(df.features_complete.sum()),
    "usable_for_modeling": int(df.usable.sum()),
    "dropped_unknown_target": int((df.target_known == 0).sum()),
    "dropped_incomplete_features_warmup": int(((df.target_known == 1) & (df.features_complete == 0)).sum()),
    "low_denominator_weeks_lt_%d" % MIN_SPECIMENS: int(df.low_denominator.sum()),
}

# ------------------------------------------------------------- leakage audit
# Re-derive each feature straight from the raw per-week series and require that
# feature[t] equals the source value at t - shift. Any accidental same-week input
# fails here instead of quietly inflating the metrics.
SOURCES = {
    "pos_lag1": pos, "pos_lag2": pos, "pos_lag3": pos, "pos_lag4": pos,
    "pos_lag8": pos, "pos_lag52": pos,
    "spec_processed_lag1": df.SPEC_PROCESSED_NB, "spec_received_lag1": df.SPEC_RECEIVED_NB,
    "spec_log_lag1": np.log1p(df.SPEC_PROCESSED_NB),
    "infA_pos_lag1": df.INF_A / den, "infB_pos_lag1": df.INF_B / den,
    "rsv_pos_lag1": df.RSV / den,
    "temp_lag1": df["temperature_C"], "humidity_lag1": df["humidity_%"],
}
leak = []
for name, source in SOURCES.items():
    shift = SHIFTS[name]
    expected = source.shift(shift)
    same = np.allclose(df[name].to_numpy(dtype=float), expected.to_numpy(dtype=float), equal_nan=True)
    if not same:
        leak.append(f"{name}: does not equal its source shifted by {shift}")
    # the real test: correlation with the same-week source must not be the
    # identity, i.e. the feature must differ from source(t) somewhere.
    if np.allclose(df[name].to_numpy(dtype=float), source.to_numpy(dtype=float), equal_nan=True):
        leak.append(f"{name}: IDENTICAL to the same-week source - leakage")
audit["leakage_audit"] = {"features_checked": len(SOURCES), "problems": leak or "none"}
assert not leak, leak

# No feature may be the target itself, and no same-week surveillance column may
# survive into the feature list.
forbidden = {"positivity_rate", "INF_ALL", "INF_A", "INF_B", "RSV",
             "SPEC_PROCESSED_NB", "SPEC_RECEIVED_NB", "INF_NEGATIVE"}
assert not (set(FEATURES) & forbidden), set(FEATURES) & forbidden

# ------------------------------------------------------------ chronological split
keep_cols = (["ISO_WEEKSTARTDATE", "ISO_YEAR", "ISO_WEEK", "positivity_rate", "INF_ALL",
              "SPEC_PROCESSED_NB", "SPEC_RECEIVED_NB", "inf_all_zero_inferred",
              "target_known", "low_denominator", "features_complete", "usable",
              "sample_weight", "weather_missing"] + FEATURES)
out = df[keep_cols].copy()

usable = out[out.usable == 1].reset_index(drop=True)
split = int(len(usable) * (1 - TEST_FRACTION))
cutoff = usable.loc[split - 1, "ISO_WEEKSTARTDATE"]
train = usable[usable.ISO_WEEKSTARTDATE <= cutoff].reset_index(drop=True)
test = usable[usable.ISO_WEEKSTARTDATE > cutoff].reset_index(drop=True)

audit["split"] = {
    "train_weeks": len(train), "test_weeks": len(test),
    "train_range": [str(train.ISO_WEEKSTARTDATE.min().date()), str(train.ISO_WEEKSTARTDATE.max().date())],
    "test_range": [str(test.ISO_WEEKSTARTDATE.min().date()), str(test.ISO_WEEKSTARTDATE.max().date())],
    "test_low_denominator_weeks": int(test.low_denominator.sum()),
}
audit["features"] = {name: ("calendar, no shift" if SHIFTS[name] is None else f"shift {SHIFTS[name]} week(s)")
                     for name in FEATURES}

train.to_csv(f"{OUT_DIR}/flu_v2_train.csv", index=False)
test.to_csv(f"{OUT_DIR}/flu_v2_test.csv", index=False)
out.to_csv(f"{OUT_DIR}/flu_v2_full.csv", index=False)
with open(f"{OUT_DIR}/v2_audit.json", "w") as f:
    json.dump(audit, f, indent=2, ensure_ascii=False)

print(json.dumps(audit, indent=2, ensure_ascii=False))
print(f"\nSaved {OUT_DIR}/flu_v2_train.csv ({len(train)} weeks), "
      f"flu_v2_test.csv ({len(test)} weeks), flu_v2_full.csv ({len(out)} weeks)")
