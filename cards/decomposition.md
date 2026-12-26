# Leakage card: decomposition before the split

**Applies to:** VMD, EMD, CEEMDAN and similar methods that use the whole input to compute every output point.

## What it is
The full series is decomposed into modes first, and training and test windows are cut from those modes afterwards.

## Why it inflates scores
Each point of a mode depends on values before *and after* it. A window that ends at time `t` therefore carries traces of what happens after `t`, which is exactly what the model has to predict. In real use those future values don't exist yet.

## What it looks like in code
```python
modes = decompose(series)          # full series
window = modes[:, t - WINDOW:t]    # cut afterwards
```

## The half-fix
```python
train_modes = decompose(series[:split])
test_modes = decompose(series[split:])   # still leaks inside the test period
```
Training no longer sees the test data, but an early test window still sees later test values.

## How to fix it
```python
past = series[t - WINDOW:t]        # cut first
modes = decompose(past)            # then decompose
```
The same must be done at training time, so that training and test inputs are built the same way.

## Looks like a leak but isn't
- A test window that reaches back into the training period. Those values are in the past at forecast time.
- Decomposing inside the model's `forward()`, if it receives only the input window.
- Decomposing training targets, if only training-period data goes in and the result is used only as a label, never as an input.

## Questions to ask of a paper
1. Is the decomposition done before or after the split?
2. Is it done per window, or once per subset?
3. If the paper doesn't say, the answer is "can't tell", not "leak".

## How we prove it
`probes/future_change.py`: change values after `t`, and check whether features up to `t` move.
