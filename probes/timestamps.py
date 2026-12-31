"""Probe 2: compare timestamps and see whether training reaches into the test period.

A pipeline is a function:  split_samples(n) -> (train_times, test_times)
A sample with forecast time t uses:
  input  : hours t - WINDOW  to  t - 1
  target : hours t           to  t + HORIZON - 1
"""
from dataclasses import dataclass

import numpy as np

from common.settings import HORIZON, WINDOW


@dataclass
class Result:
    verdict: str        # "leak", "no leak found" or "can't tell"
    late_train: int     # training samples that use hours from the test period
    n_train: int
    seen_test: int      # test samples whose target hours also appear in training
    n_test: int

    @property
    def evidence(self):
        return (f"{self.late_train}/{self.n_train} train samples reach the test period, "
                f"{self.seen_test}/{self.n_test} test targets seen in training")


def hours_used(t):
    """Every hour a training sample touches, input and target together."""
    return set(range(t - WINDOW, t + HORIZON))


def target_hours(t):
    return set(range(t, t + HORIZON))


def timestamps_probe(train_times, test_times):
    train = [int(t) for t in np.sort(train_times)]
    test = [int(t) for t in np.sort(test_times)]
    if not train or not test:
        return Result("can't tell", 0, len(train), 0, len(test))

    test_start = test[0]                    # the first hour the model has to predict
    late_train = sum(t + HORIZON > test_start for t in train)

    seen_hours = set().union(*(hours_used(t) for t in train))
    seen_test = sum(bool(target_hours(t) & seen_hours) for t in test)

    verdict = "leak" if late_train else "no leak found"
    return Result(verdict, late_train, len(train), seen_test, len(test))
