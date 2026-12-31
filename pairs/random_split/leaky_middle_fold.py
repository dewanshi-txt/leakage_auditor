"""LEAKY (the half-fix): no shuffling, but the test fold sits in the middle.

This is one fold of ordinary K-fold cross-validation without shuffling. The time
order is kept, so it looks safe, but the model also trains on what came AFTER the test fold.
"""
import numpy as np

from pairs.random_split.settings import sample_times


def split_samples(n):
    folds = np.array_split(sample_times(n), 5)
    test = folds[2]
    train = np.concatenate(folds[:2] + folds[3:])   # LEAK: folds 3 and 4 come after the test fold
    return train, test
