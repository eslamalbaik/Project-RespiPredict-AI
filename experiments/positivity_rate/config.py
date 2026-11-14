"""Shared settings for the v2 positivity-rate pipeline. Every date that touches
the train/test boundary lives here so no script can silently disagree."""
import pandas as pd

TEST_START = pd.Timestamp("2024-01-01")   # first target week scored; nothing on/after it is used for fitting anything
VAL_START = pd.Timestamp("2022-01-03")   # model and setup choices are made on target weeks in [VAL_START, TEST_START)
HORIZONS = [1, 2, 4]                      # weeks ahead
MIN_SPECIMENS = 10                        # below this, positivity is too noisy to be a target
REFIT_EVERY = 4                           # rolling-origin refit cadence (weeks)
COVID = (pd.Timestamp("2020-03-09"), pd.Timestamp("2021-06-28"))
# Weather climatology windows (for anomalies) must end before TEST_START
CLIM_WINDOW = {"noaa": (2010, 2018), "open-meteo": (2019, 2023)}
