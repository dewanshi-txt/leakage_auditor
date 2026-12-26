"""Settings shared by the clean and leaky scripts, so only the leaking step differs."""
import numpy as np
from vmdpy import VMD

WINDOW = 168        # each sample looks back 7 days (hourly data)
STEP = 24           # one forecast per day
TRAIN_FRAC = 0.7    # first 70% of the series is training data


def decompose(x):
    """Split a 1-D signal into 3 modes. Returns an array of shape (3, len(x))."""
    modes, _, _ = VMD(x, alpha=2000, tau=0.0, K=3, DC=0, init=1, tol=1e-7)
    return modes


def forecast_times(n):
    """The times at which we stand and forecast. At time t we may use series[:t] only."""
    return np.arange(WINDOW, n + 1, STEP)


def train_end(n):
    """Where the test period starts, rounded down to a forecast time."""
    return int(n * TRAIN_FRAC) // STEP * STEP
