"""CLEAN: learn the mean and std from training rows only, then apply them everywhere."""
from common.settings import train_end
from pairs.scaling.settings import apply_scaler, cut_windows, fit_scaler


def build_features(series):
    split = train_end(len(series))
    scaler = fit_scaler(series[:split])      # training rows only
    return cut_windows(apply_scaler(series, scaler))
