"""LEAKY: a centred 5-hour average (t-2 to t+2)."""
import pandas as pd

from pairs.future_values.settings import cut_windows


def build_features(series):
    smooth = pd.Series(series).rolling(5, min_periods=1, center=True).mean()   # LEAK: 2 hours ahead
    return cut_windows(smooth)
