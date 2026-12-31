"""The samples that all window-split scripts share. Here a forecast is made every hour."""
import numpy as np

from common.settings import HORIZON, WINDOW


def hourly_times(n):
    """Every hour that has a full input window before it and a full target after it."""
    return np.arange(WINDOW, n - HORIZON + 1)
