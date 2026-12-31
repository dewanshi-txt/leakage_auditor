import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from common.series import make_series
from common.settings import HORIZON
from pairs.future_values.settings import cut_windows
from probes.future_change import future_change_probe
from probes.timestamps import hours_used, target_hours, timestamps_probe
from run_all import pick_cuts


def test_dry_run_900_and_924():
    """Test sample at hour 900, training sample at hour 924."""
    assert min(hours_used(924)) == 756                       # 924 - 168
    assert target_hours(900) <= hours_used(924)              # hours 900-923 are all in the input
    assert timestamps_probe([924], [900]).verdict == "leak"


def test_training_may_touch_the_boundary_but_not_cross_it():
    assert timestamps_probe([816], [840]).verdict == "no leak found"   # target ends at hour 839
    assert timestamps_probe([817], [840]).verdict == "leak"            # target ends at hour 840


def test_test_inputs_may_reach_back_into_training():
    """The test window at 840 is made only of training hours, and that is fine."""
    assert timestamps_probe([700, 816], [840, 864]).verdict == "no leak found"


def test_empty_split_is_not_called_clean():
    assert timestamps_probe([], [840]).verdict == "can't tell"


def test_probe_1_cannot_see_a_random_split():
    """Why a second probe is needed: the windows themselves use only the past."""
    series = make_series()
    result = future_change_probe(cut_windows, series, pick_cuts(len(series)))
    assert result.verdict == "no leak found"


def test_dry_run_830():
    """Training sample at hour 830, test period from hour 840."""
    target = target_hours(830)
    assert (min(target), max(target)) == (830, 853)
    assert len([hour for hour in target if hour >= 840]) == 14


def test_smallest_safe_gap():
    """TimeSeriesSplit(gap=HORIZON - 1) is exactly enough, and one less is not."""
    hours = np.arange(1000).reshape(-1, 1)      # one sample per hour
    for gap, expected in [(HORIZON - 1, "no leak found"), (HORIZON - 2, "leak")]:
        train, test = list(TimeSeriesSplit(n_splits=3, gap=gap).split(hours))[-1]
        assert timestamps_probe(train, test).verdict == expected
