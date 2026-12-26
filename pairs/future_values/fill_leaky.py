"""LEAKY: fill each gap with the NEXT value seen after it."""
from pairs.future_values.settings import cut_windows, with_outages


def build_features(series):
    filled = with_outages(series).bfill()    # LEAK: only when a gap crosses the forecast time
    return cut_windows(filled.ffill())       # ffill covers a gap at the very end
