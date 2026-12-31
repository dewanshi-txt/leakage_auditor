"""Probe 1: change the future and see whether past features move.

A pipeline is a function:  build_features(series) -> (features, times)
  features[i] : the model input for sample i
  times[i]    : when that forecast is made, so sample i may use series[:times[i]] only
"""
from dataclasses import dataclass

import numpy as np

TOLERANCE = 1e-6   # percent; anything smaller is floating-point rounding


@dataclass
class Result:
    verdict: str        # "leak", "no leak found" or "can't tell"
    change_pct: float   # biggest movement of past features, as % of their spread
    worst_cut: int      # the cut where that happened

    @property
    def evidence(self):
        return f"past features moved {self.change_pct:.1f}%"


def change_future(series, cut):
    """Copy the series and add noise from position `cut` onwards. The past is untouched."""
    rng = np.random.default_rng(cut)   # different noise at each cut, same on every run
    changed = series.copy()
    changed[cut:] += rng.normal(0, 2 * series.std(), len(series) - cut)
    return changed


def future_change_probe(build_features, series, cuts):
    before, times = build_features(series)
    worst, worst_cut, future_moved = 0.0, cuts[0], False

    for cut in cuts:
        after, _ = build_features(change_future(series, cut))

        past = times <= cut              # samples that used only unchanged data
        if not past.any():
            raise ValueError(f"No sample ends by cut {cut}, so there is nothing to compare")

        difference = after[past] - before[past]
        change = 100 * np.sqrt((difference ** 2).mean(axis=1)).max() / before[past].std()
        if change > worst:
            worst, worst_cut = change, cut

        # Sanity check: features AFTER the cut should move, or the test proves nothing
        if (~past).any() and not np.allclose(after[~past], before[~past]):
            future_moved = True

    if worst > TOLERANCE:
        verdict = "leak"
    elif future_moved:
        verdict = "no leak found"
    else:
        verdict = "can't tell"
    return Result(verdict, worst, worst_cut)
