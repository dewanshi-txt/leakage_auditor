"""LEAKY: decompose the whole series first, then cut out windows."""
import numpy as np

from common.settings import WINDOW, forecast_times
from pairs.decomposition.settings import decompose


def build_features(series):
    times = forecast_times(len(series))
    modes = decompose(series)            # LEAK: VMD sees the full series, test period included
    features = []
    for t in times:
        window = modes[:, t - WINDOW:t]  # looks like the past, but was computed using the future
        features.append(window.ravel())
    return np.array(features), times
