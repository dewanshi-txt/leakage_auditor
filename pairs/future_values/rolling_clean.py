"""CLEAN: a 5-hour average that looks backwards (t-4 to t)."""
import pandas as pd

from pairs.future_values.settings import cut_windows


def build_features(series):
    smooth = pd.Series(series).rolling(5, min_periods=1).mean()
    return cut_windows(smooth)
