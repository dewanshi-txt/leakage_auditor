"""LEAKY (the half-fix): leave a gap before the split, but make it shorter than the horizon."""
from common.settings import train_end
from pairs.window_split.settings import hourly_times

GAP = 12   # hours; the target is 24 hours long, so this is not enough


def split_samples(n):
    times = hourly_times(n)
    split = train_end(n)
    train = times[times + GAP <= split]   # LEAK: up to 12 target hours still cross the split
    test = times[times >= split]
    return train, test
