"""One synthetic hourly series that every example shares."""
import numpy as np


def make_series(n=1200, seed=0):
    """Daily cycle + weekly cycle + noise that carries over from hour to hour."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)

    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.9 * noise[i - 1] + rng.normal(0, 0.15)

    daily = np.sin(2 * np.pi * t / 24)
    weekly = 0.5 * np.sin(2 * np.pi * t / 168)
    return daily + weekly + noise
