"""CLEAN: fill each gap with the LAST value seen before it."""
from pairs.future_values.settings import cut_windows, with_outages


def build_features(series):
    filled = with_outages(series).ffill()
    return cut_windows(filled)
