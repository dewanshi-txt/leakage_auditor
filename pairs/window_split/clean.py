"""CLEAN: drop training samples whose target would run into the test period."""
from common.settings import HORIZON, train_end
from pairs.window_split.settings import hourly_times


def split_samples(n):
    times = hourly_times(n)
    split = train_end(n)
    train = times[times + HORIZON <= split]   # the whole target must end before the split
    test = times[times >= split]
    return train, test
