# ARIMA model for predicting the weekly flu cases.

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA

train = pd.read_csv("Data Set/flu_train.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test = pd.read_csv("Data Set/flu_test.csv", parse_dates=["ISO_WEEKSTARTDATE"])

history = list(train["INF_ALL"])
pred = []

# predict one week, then add the real value to the history before the next one
for actual in test["INF_ALL"]:
    model = ARIMA(history, order=(2, 1, 2)).fit()
    pred.append(model.forecast(1)[0])
    history.append(actual)

pred = np.array(pred)
y_test = test["INF_ALL"]

print("MAE ", round(mean_absolute_error(y_test, pred), 2))
print("RMSE", round(np.sqrt(mean_squared_error(y_test, pred)), 2))
print("R2  ", round(r2_score(y_test, pred), 4))

out = pd.DataFrame({
    "date": test["ISO_WEEKSTARTDATE"],
    "actual": y_test,
    "predicted": pred,
})
out.to_csv("Data Set/arima_predictions.csv", index=False)
