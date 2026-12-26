"""LEAKY (the half-fix): split first, then decompose train and test separately.

Training data no longer sees the test period, so this looks fixed. But the test
part is decomposed in one go, so an early test window still sees later test values.
"""
import numpy as np

from common.settings import WINDOW, forecast_times, train_end
from pairs.decomposition.settings import decompose


def build_features(series):
    times = forecast_times(len(series))
    split = train_end(len(series))
    train_modes = decompose(series[:split])
    test_modes = decompose(series[split:])   # LEAK: the whole test period at once
    modes = np.concatenate([train_modes, test_modes], axis=1)
    features = []
    for t in times:
        window = modes[:, t - WINDOW:t]
        features.append(window.ravel())
    return np.array(features), times
