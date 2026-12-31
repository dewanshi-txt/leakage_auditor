"""CLEAN: split by time. Train on the earlier samples, test on the later ones."""
from common.settings import HORIZON, train_end
from pairs.random_split.settings import sample_times


def split_samples(n):
    times = sample_times(n)
    split = train_end(n)
    train = times[times + HORIZON <= split]   # inputs and targets both end before the test period
    test = times[times >= split]
    return train, test
