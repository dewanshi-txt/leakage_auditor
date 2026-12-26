"""Helpers shared by the future-value scripts."""
import numpy as np
import pandas as pd

from common.settings import WINDOW, forecast_times

OUTAGE_EVERY = 37   # the sensor fails every 37 hours...
OUTAGE_HOURS = 6    # ...and stays off for 6 hours


def with_outages(series):
    """Copy the series and blank out the hours when the sensor was off."""
    x = pd.Series(series).copy()
    for start in range(OUTAGE_EVERY, len(x), OUTAGE_EVERY):
        x.iloc[start:start + OUTAGE_HOURS] = np.nan
    return x


def cut_windows(column):
    """For each forecast time t, take the WINDOW values before it."""
    values = np.asarray(column)
    times = forecast_times(len(values))
    features = np.array([values[t - WINDOW:t] for t in times])
    return features, times
