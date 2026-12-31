"""LEAKY: build all the windows first, then cut the list of windows in two by time."""
from common.settings import train_end
from pairs.window_split.settings import hourly_times


def split_samples(n):
    times = hourly_times(n)
    split = train_end(n)
    train = times[times < split]    # LEAK: forecast made before the split, but its target crosses it
    test = times[times >= split]
    return train, test
