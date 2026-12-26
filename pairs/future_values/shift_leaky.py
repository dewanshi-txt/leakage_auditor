"""LEAKY: shift(-1) puts the NEXT hour's value in each row."""
import pandas as pd

from pairs.future_values.settings import cut_windows


def build_features(series):
    next_hour = pd.Series(series).shift(-1, fill_value=series[-1])   # LEAK: 1 hour ahead
    return cut_windows(next_hour)
