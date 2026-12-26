"""CLEAN: cut out the past window first, then decompose only that window."""
import numpy as np

from common.settings import WINDOW, forecast_times
from pairs.decomposition.settings import decompose


def build_features(series):
    times = forecast_times(len(series))
    features = []
    for t in times:
        past = series[t - WINDOW:t]      # nothing from time t onwards
        modes = decompose(past)          # VMD sees only the past
        features.append(modes.ravel())
    return np.array(features), times
