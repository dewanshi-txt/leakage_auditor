# Leakage card: random split on time-ordered data

**Applies to:** shuffled train/test splits, and K-fold cross-validation, on data where order matters.

## What it is
Samples from later in time go into training while earlier ones go into the test set. The features can be perfectly clean. The leak is in *who gets which sample*.

## Why it inflates scores
A sample forecast at hour 924 uses hours 756-923 as input. If it is in training and the sample at hour 900 is in the test set, the model has already been shown hours 900-923, which are the test sample's answers. The model can recall them instead of forecasting.

## What it looks like in code
```python
train_test_split(X, y)              # shuffles by default
KFold(n_splits=5, shuffle=True)
```

## The half-fix
```python
KFold(n_splits=5)                   # no shuffling, but middle folds train on later data
```

## How to fix it
```python
train_test_split(X, y, shuffle=False)
TimeSeriesSplit(n_splits=5)         # always trains on the past, tests on the future
```
If targets are longer than one step, also leave a gap so that training targets end before the test period starts.

## Looks like a leak but isn't
- Shuffling the training samples among themselves *after* a time split, for example between training epochs.
- A test window that reaches back into the training period.

## Judgement call
K-fold with a gap on both sides of the test fold hides the test answers but still trains on later data. This probe flags it. Some authors accept it for stable series, so read the paper's reasoning before calling it a mistake.

## Questions to ask of a paper
1. Was the split made by time or at random?
2. If cross-validation was used, does any fold train on later data?
3. If the paper doesn't say, the answer is "can't tell", not "leak".

## How we prove it
`probes/timestamps.py`: list the hours each training sample touches, and check whether any fall in the test period.
