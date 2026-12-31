"""LEAKY: shuffle the samples, then split. This is train_test_split's default behaviour."""
import numpy as np

from common.settings import TRAIN_FRAC
from pairs.random_split.settings import sample_times


def split_samples(n):
    times = sample_times(n)
    shuffled = np.random.default_rng(0).permutation(times)   # LEAK: time order is lost
    size = int(len(times) * TRAIN_FRAC)
    return shuffled[:size], shuffled[size:]
