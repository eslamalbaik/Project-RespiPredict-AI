# Cleans the WHO influenza file before it is used to build the dataset.
# Output: Data Set/saudi_influenza_who_2015_2026_cleaned.csv

import pandas as pd

df = pd.read_csv("Data Set/Data Set/saudi_influenza_who_2015_2026.csv")

# these columns are empty for Saudi Arabia in this export
empty = [c for c in df.columns if df[c].isna().all()]
df = df.drop(columns=empty)
print("dropped empty columns:", empty)

df["ISO_WEEKSTARTDATE"] = pd.to_datetime(df["ISO_WEEKSTARTDATE"])
df = df.sort_values("ISO_WEEKSTARTDATE").reset_index(drop=True)

# two weeks in 2020 have no processed count, so we use the received count
df["SPEC_PROCESSED_NB"] = df["SPEC_PROCESSED_NB"].fillna(df["SPEC_RECEIVED_NB"])

# an empty cell in the virus columns means there were no detections that week
counts = [c for c in df.columns
          if c not in ["COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK", "ISO_WEEKSTARTDATE"]]
df[counts] = df[counts].fillna(0).astype(int)

print("rows:", len(df), " columns:", df.shape[1])
print("missing values left:", df.isna().sum().sum())

df.to_csv("Data Set/saudi_influenza_who_2015_2026_cleaned.csv", index=False)
