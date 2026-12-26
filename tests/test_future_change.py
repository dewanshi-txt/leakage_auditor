import numpy as np
import pandas as pd
import pytest

from common.series import make_series
from common.settings import train_end
from pairs.decomposition import leaky_split_first
from pairs.future_values import fill_leaky
from pairs.scaling import leaky_refit_on_test
from probes.future_change import change_future, future_change_probe
from run_all import audit, load_labels


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("row", load_labels(), ids=lambda r: r["script"])
def test_matches_answer_key(row, seed):
    assert audit(row["script"], seed).verdict == row["expected"]


def test_past_is_never_touched():
    series = make_series()
    changed = change_future(series, 800)
    assert (changed[:800] == series[:800]).all()
    assert (changed[800:] != series[800:]).all()


# The scaling dry run: 10, 12, 11, 13 | 40, 42
TINY = np.array([10., 12., 11., 13., 40., 42.])
TIMES = np.arange(1, 7)


def test_dry_run_leaky_scaler():
    leaky = lambda s: ((s - s.mean()).reshape(-1, 1), TIMES)
    assert future_change_probe(leaky, TINY, [4]).verdict == "leak"


def test_dry_run_clean_scaler():
    clean = lambda s: ((s - s[:4].mean()).reshape(-1, 1), TIMES)
    assert future_change_probe(clean, TINY, [4]).verdict == "no leak found"


@pytest.mark.parametrize("half_fix", [leaky_split_first, leaky_refit_on_test], ids=["vmd", "scaler"])
def test_half_fix_is_missed_with_only_one_cut(half_fix):
    """Why we use several cuts: at the split itself, the half-fix looks clean."""
    series = make_series()
    split = train_end(len(series))
    result = future_change_probe(half_fix.build_features, series, [split])
    assert result.verdict == "no leak found"


def test_pipeline_that_ignores_its_input_is_not_called_clean():
    constant = lambda s: (np.arange(6.).reshape(-1, 1), TIMES)
    assert future_change_probe(constant, TINY, [4]).verdict == "can't tell"


@pytest.mark.parametrize("width, expected", [(5, [838, 839]), (7, [837, 838, 839])])
def test_which_hours_a_centred_average_changes(width, expected):
    """Worked out by hand first: a centred average looks (width - 1) / 2 hours ahead."""
    series = make_series()
    average = lambda s: pd.Series(s).rolling(width, center=True, min_periods=1).mean()
    moved = np.flatnonzero(average(series) != average(change_future(series, 840)))
    assert [hour for hour in moved if hour < 840] == expected


def test_backfill_is_missed_when_no_gap_crosses_a_cut():
    """Why we try every forecast time: these three cuts miss the backfill leak."""
    result = future_change_probe(fill_leaky.build_features, make_series(), [840, 960, 1080])
    assert result.verdict == "no leak found"


def test_each_cut_gets_different_noise():
    """With the same noise at every cut, one unlucky small value could hide a leak."""
    series = make_series()
    first_noise = {cut: change_future(series, cut)[cut] - series[cut] for cut in [840, 864, 888]}
    assert len({round(v, 9) for v in first_noise.values()}) == 3
