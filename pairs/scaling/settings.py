"""The scaling steps, shared by the clean and leaky scripts."""
import numpy as np

from common.settings import WINDOW, forecast_times


def fit_scaler(x):
    """Learn two numbers from the data: its mean and its standard deviation."""
    return x.mean(), x.std()


def apply_scaler(x, scaler):
    mean, std = scaler
    return (x - mean) / std


def cut_windows(scaled):
    """For each forecast time t, take the WINDOW values before it."""
    times = forecast_times(len(scaled))
    features = np.array([scaled[t - WINDOW:t] for t in times])
    return features, times
