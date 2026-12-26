"""LEAKY (the half-fix): fit one scaler on train and a second one on test.

This is what calling scaler.fit_transform(test) instead of scaler.transform(test)
does. Training is safe, but every test window is scaled using later test values.
"""
import numpy as np

from common.settings import train_end
from pairs.scaling.settings import apply_scaler, cut_windows, fit_scaler


def build_features(series):
    split = train_end(len(series))
    train, test = series[:split], series[split:]
    scaled_train = apply_scaler(train, fit_scaler(train))
    scaled_test = apply_scaler(test, fit_scaler(test))   # LEAK: the whole test period at once
    return cut_windows(np.concatenate([scaled_train, scaled_test]))
