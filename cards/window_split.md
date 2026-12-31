# Leakage card: windows built before the split

**Applies to:** any forecasting model trained on sliding windows, especially with long forecast horizons.

## What it is
All windows are built from the full series, and the list of windows is then cut in two by time. The order is respected, but the last training windows have targets that run past the cut and into the test period.

## Why it inflates scores
With a split at hour 840 and a 24-hour horizon, the training sample at hour 830 has hours 830-853 as its target. Hours 840-853 belong to the test period, so the model is trained on 14 hours of test answers.

Only the samples near the boundary are affected, so the effect is often small. It grows with a longer horizon, a shorter test period, or many folds, because every fold has its own boundary.

## What it looks like in code
```python
X, y = make_windows(series)
X_train, X_test = X[:cut], X[cut:]      # the last training targets cross the cut
```

## The half-fix
Leaving a gap that is shorter than the forecast horizon.

## How to fix it
```python
train = make_windows(series[:split])            # split first, then build windows
test = make_windows(series[split - WINDOW:])    # test inputs may reach back
```
Or keep a gap: drop every training sample with `t + HORIZON > split`. In scikit-learn, with one sample per time step, that is `TimeSeriesSplit(gap=HORIZON - 1)`.

## Looks like a leak but isn't
- A test **input** that reaches back into the training period. Those values are known at forecast time.
- Neighbouring training windows that overlap each other.
- Windows built first and split later, if the crossing samples are dropped.

## Questions to ask of a paper
1. Were the windows built before or after the split?
2. Is there a gap, and is it at least as long as the forecast horizon?
3. If the paper doesn't say, the answer is "can't tell", not "leak".

## How we prove it
`probes/timestamps.py`: list the hours each training sample touches, and check whether any fall in the test period.
