"""LEAKY: learn the mean and std from all rows, test period included."""
from pairs.scaling.settings import apply_scaler, cut_windows, fit_scaler


def build_features(series):
    scaler = fit_scaler(series)              # LEAK: the test rows shape the mean and std
    return cut_windows(apply_scaler(series, scaler))
