"""Shared settings for the v2/v3 positivity-rate pipeline. Every date that touches
a split boundary lives here so no script can silently disagree.

Time split (by TARGET week, rolling origin inside every period):
    train       2017-01 .. 2022-12   fitting only
    validation  2023-01 .. 2023-12   model / hyperparameter selection + conformal calibration
    test        2024-01 .. end       scored once, for the configurations chosen on validation
"""
import pandas as pd

VAL_START = pd.Timestamp("2023-01-01")    # first target week of the validation period
TEST_START = pd.Timestamp("2024-01-01")   # first target week of the test period
HORIZONS = [1, 2, 4]                      # weeks ahead
MIN_SPECIMENS = 10                        # below this, positivity is too noisy to be a target
REFIT_EVERY = 4                           # rolling-origin refit cadence (weeks)
COVID = (pd.Timestamp("2020-03-09"), pd.Timestamp("2021-06-28"))
# Weather climatology windows (for anomalies) must end before VAL_START, so that
# neither the validation/calibration period nor the test period shapes the anomalies.
CLIM_WINDOW = {"noaa": (2010, 2018), "open-meteo": (2019, 2022)}

# Hyperparameter grids, searched on the validation period only
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]
HGB_GRID = [dict(max_depth=2, learning_rate=0.05), dict(max_depth=3, learning_rate=0.05)]
LSTM_HIDDEN = [16, 32]

# Statistical evaluation
BOOTSTRAP_BLOCK = 8          # weeks; moving-block length for the loss-differential bootstrap
BOOTSTRAP_BLOCKS_SENS = [4, 8, 12]
BOOTSTRAP_B = 5000
PI_LEVELS = [0.80, 0.95]     # nominal prediction-interval coverage
PI_ROLLING_WINDOW = 52       # weeks of most recent realised residuals for rolling conformal
SEED = 42
