# LSTM model for predicting the weekly flu cases.

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

torch.manual_seed(42)

train = pd.read_csv("Data Set/flu_train.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test = pd.read_csv("Data Set/flu_test.csv", parse_dates=["ISO_WEEKSTARTDATE"])
df = pd.concat([train, test], ignore_index=True)

# set this to False to run the baseline without wind
use_wind = True

features = ["INF_ALL", "positivity_rate", "temperature_C", "humidity_pct"]
if use_wind:
    features.append("wind_speed_ms")

print("features:", features)

# fit the scaler on the training rows only, so the test weeks don't affect the scale
scaler = MinMaxScaler()
scaler.fit(df.loc[:len(train) - 1, features])
scaled = scaler.transform(df[features])

# each sample is 8 weeks of history and the target is the cases of the next week
window = 8
x, y, actual, dates = [], [], [], []
for i in range(len(df) - window):
    x.append(scaled[i:i + window])
    y.append(scaled[i + window, 0])
    actual.append(df["INF_ALL"].iloc[i + window])
    dates.append(df["ISO_WEEKSTARTDATE"].iloc[i + window])

x = np.array(x, dtype="float32")
y = np.array(y, dtype="float32")
dates = pd.Series(dates)

is_test = (dates > train["ISO_WEEKSTARTDATE"].max()).values
x_train = torch.tensor(x[~is_test])
y_train = torch.tensor(y[~is_test]).reshape(-1, 1)
x_test = torch.tensor(x[is_test])
y_test = np.array(actual)[is_test]
print("train samples:", len(x_train), " test samples:", len(x_test))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(len(features), 32, batch_first=True)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h[:, -1])


model = Net()
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# train in small batches instead of the whole set at once
data = torch.utils.data.TensorDataset(x_train, y_train)
loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True)

for epoch in range(100):
    for xb, yb in loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    if (epoch + 1) % 20 == 0:
        print("epoch", epoch + 1, "loss", round(loss.item(), 5))

model.eval()
with torch.no_grad():
    pred = model(x_test).numpy().flatten()

# the scaler was fitted on all the features, so undo the scaling of the first one
low = scaler.data_min_[0]
high = scaler.data_max_[0]
pred = pred * (high - low) + low

print("\nMAE ", round(mean_absolute_error(y_test, pred), 2))
print("RMSE", round(np.sqrt(mean_squared_error(y_test, pred)), 2))
print("R2  ", round(r2_score(y_test, pred), 4))

out = pd.DataFrame({
    "date": dates[is_test],
    "actual": y_test,
    "predicted": pred,
})
out.to_csv("Data Set/lstm_predictions.csv", index=False)
