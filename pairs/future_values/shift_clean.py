"""CLEAN: shift(1) puts the PREVIOUS hour's value in each row."""
import pandas as pd

from pairs.future_values.settings import cut_windows


def build_features(series):
    previous_hour = pd.Series(series).shift(1, fill_value=series[0])
    return cut_windows(previous_hour)
