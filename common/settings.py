"""Settings every example shares, so only the leaking step differs."""
import numpy as np

WINDOW = 168        # each sample looks back 7 days (hourly data)
HORIZON = 24        # each sample predicts the next 24 hours
STEP = 24           # one forecast per day
TRAIN_FRAC = 0.7    # first 70% of the series is training data


def forecast_times(n):
    """The times at which we stand and forecast. At time t we may use series[:t] only."""
    return np.arange(WINDOW, n + 1, STEP)


def train_end(n):
    """Where the test period starts, rounded down to a forecast time."""
    return int(n * TRAIN_FRAC) // STEP * STEP
