"""CLEAN: cut out the past window first, then decompose only that window."""
import numpy as np

from pairs.decomposition.settings import WINDOW, decompose, forecast_times


def build_features(series):
    times = forecast_times(len(series))
    features = []
    for t in times:
        past = series[t - WINDOW:t]      # nothing from time t onwards
        modes = decompose(past)          # VMD sees only the past
        features.append(modes.ravel())
    return np.array(features), times
