# Random Forest model for predicting the weekly flu cases.

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

train = pd.read_csv("Data Set/flu_train.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test = pd.read_csv("Data Set/flu_test.csv", parse_dates=["ISO_WEEKSTARTDATE"])

# the lag features need the weeks before, so we build them on the full series
# and split again afterwards
df = pd.concat([train, test], ignore_index=True)
df["lag1"] = df["INF_ALL"].shift(1)
df["lag2"] = df["INF_ALL"].shift(2)
df["mean4"] = df["INF_ALL"].shift(1).rolling(4).mean()

# week number as sin and cos so week 52 and week 1 are close to each other
df["week_sin"] = np.sin(2 * np.pi * df["ISO_WEEK"] / 52)
df["week_cos"] = np.cos(2 * np.pi * df["ISO_WEEK"] / 52)

# set this to False to run the baseline without wind
use_wind = True

features = ["lag1", "lag2", "mean4", "positivity_rate", "week_sin", "week_cos",
            "temperature_C", "humidity_pct"]
if use_wind:
    features.append("wind_speed_ms")

print("features:", features)
df = df.dropna(subset=features)

is_test = df["ISO_WEEKSTARTDATE"] > train["ISO_WEEKSTARTDATE"].max()
x_train = df.loc[~is_test, features]
y_train = df.loc[~is_test, "INF_ALL"]
x_test = df.loc[is_test, features]
y_test = df.loc[is_test, "INF_ALL"]

model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42)
model.fit(x_train, y_train)
pred = model.predict(x_test)

print("MAE ", round(mean_absolute_error(y_test, pred), 2))
print("RMSE", round(np.sqrt(mean_squared_error(y_test, pred)), 2))
print("R2  ", round(r2_score(y_test, pred), 4))

print("\nfeature importance:")
importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
for name, value in importance.items():
    print(f"  {name:16s} {value:.4f}")

out = pd.DataFrame({
    "date": df.loc[is_test, "ISO_WEEKSTARTDATE"],
    "actual": y_test,
    "predicted": pred,
})
out.to_csv("Data Set/rf_predictions.csv", index=False)
