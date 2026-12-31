"""The samples that all random-split scripts share. Only the way they are split differs."""
from common.settings import HORIZON, forecast_times


def sample_times(n):
    """Forecast times that still have a full target (the next HORIZON hours) after them."""
    times = forecast_times(n)
    return times[times + HORIZON <= n]
