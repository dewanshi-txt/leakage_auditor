# Leakage card: scaler fitted on all the data

**Applies to:** standard scaling, min-max scaling, and any step that learns numbers from the data, such as filling gaps with the mean.

## What it is
The scaler learns its numbers (mean and standard deviation, or minimum and maximum) from every row, including the test period. Those numbers are then used to scale the training data and the test inputs.

## Why it matters
Every scaled value carries a summary of the test period. With standard scaling that summary is only two numbers, so the effect on scores is often small. It can grow when the test period sits at a very different level from training, or when there is little data.

## What it looks like in code
```python
scaled = scaler.fit_transform(data)      # all rows
train, test = scaled[:split], scaled[split:]
```

## The half-fix
```python
train = scaler.fit_transform(train)
test = scaler.fit_transform(test)        # still leaks inside the test period
```
Each test window is now scaled using later test values.

## How to fix it
```python
scaler.fit(data[:split])                 # training rows only
scaled = scaler.transform(data)
```

## Looks like a leak but isn't
- An early training window scaled with the mean of the *whole training period*. The training data is all known before the test period starts, so test scores stay honest.
- Scaling each window by its own mean and std, if the window holds only past values.
- Refitting the scaler during testing on data up to the forecast time.

## Questions to ask of a paper
1. Which rows was the scaler fitted on?
2. Was it fitted once, or again on the test set?
3. If the paper doesn't say, the answer is "can't tell", not "leak".

## How we prove it
`probes/future_change.py`: change the test period, and check whether earlier scaled values move.
